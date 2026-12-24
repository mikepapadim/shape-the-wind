package demo.wind;

import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/** Changes a shape so that the wind pushes less, by asking the network which way is downhill. */
final class Sculptor {

    /** @param air along, across and pressure for each square @param drag,lift in the units of {@link Tunnels.Result} */
    record Look(float[] air, float drag, float lift) {
    }

    private static final int COPIES = 4;
    private static final int[] RIGHT = {0, 1, -1, 0}; // the copies are not quite in the same place, so that a slope that only
    private static final int[] DOWN = {0, -1, 0, 1}; // one exact place has does not count
    static final int STEPS = 72;

    private final Guess network;
    private final Tensor copies = Tensor.persistent(Tensor.zeros(COPIES, 1, Shape.HEIGHT, Shape.WIDTH)).requiresGrad(true);
    private float[] shape;
    private float[] locked;
    private float area;
    private int step;
    private int left; // the room for the new shape: a little more than the old one had
    private int right;
    private int top;
    private int bottom;

    Sculptor(Guess network) {
        this.network = network;
        network.parameters().forEach(weight -> weight.requiresGrad(false)); // this time the shape learns, not the network
    }

    Look look(float[] distance) {
        try (var scope = Grad.inferenceScope()) {
            var guess = network.look(Tensor.of(distance, 1, 1, Shape.HEIGHT, Shape.WIDTH));
            JitnnRuntime.sync(Grad.keep(guess.air()), Grad.keep(guess.push()));
            float[] air = guess.air().toFloatArray();
            for (int i = 0; i < air.length; i++) {
                air[i] /= Training.scale(i / Shape.SQUARES);
            }
            float[] push = guess.push().toFloatArray();
            return new Look(air, 100 * (float) Math.exp(push[0]), 100 * push[1]);
        }
    }

    /** @param locked distance to what has to stay; far away everywhere if nothing has to */
    void begin(float[] distance, float[] locked) {
        shape = distance.clone();
        this.locked = locked;
        area = Shape.area(distance);
        step = 0;
        left = Shape.WIDTH;
        top = Shape.HEIGHT;
        right = 0;
        bottom = 0;
        for (int i = 0; i < distance.length; i++) {
            if (distance[i] < 0) {
                left = Math.min(left, i % Shape.WIDTH);
                right = Math.max(right, i % Shape.WIDTH + 1);
                top = Math.min(top, i / Shape.WIDTH);
                bottom = Math.max(bottom, i / Shape.WIDTH + 1);
            }
        }
        left = Math.max(Shape.LEFT, left - 9);
        right = Math.min(Shape.RIGHT, right + 18);
        top = Math.max(Shape.TOP, top - 3);
        bottom = Math.min(Shape.BOTTOM, bottom + 3);
    }

    int step() {
        return step;
    }

    // tag::sculptor[]
    /** One small change. The wind, the network and its weights stay as they are: only the surface moves. */
    float[] improve() {
        float[] slope = slope(Shape.distance(Shape.walls(shape)));
        float steepest = 1e-9f;
        for (int i = 0; i < slope.length; i++) {
            steepest = Math.max(steepest, Math.abs(shape[i]) < 2 ? Math.abs(slope[i]) : 0);
        }
        float most = 0.9f - 0.6f * step / STEPS; // squares that the surface moves
        float[] round = Shapes.smooth(shape, 4);
        for (int i = 0; i < shape.length; i++) {
            shape[i] = 0.4f * shape[i] + 0.6f * round[i] - most * Math.clamp(slope[i] / steepest, -1f, 1f);
        }
        shape = sameArea(shape); // or it would just vanish
        float[] distance = Shape.distance(Shape.walls(shape));
        for (int i = 0; i < shape.length; i++) {
            shape[i] = Math.abs(shape[i]) < 1 ? shape[i] : 0.4f * shape[i] + 0.6f * distance[i];
        }
        step++;
        return distance;
    }

    /** For each square: how much more the wind would push if the surface were further away from here. */
    private float[] slope(float[] distance) {
        copies.copyFrom(moved(distance));
        Tensor push = network.look(copies).push();
        push.narrow(1, 0, 1).mean().backward(); // through all layers, back to the shape
        float[] all = copies.grad().toFloatArray();
        copies.zeroGrad();
        var slope = new float[Shape.SQUARES];
        for (int copy = 0; copy < COPIES; copy++) {
            for (int i = 0; i < slope.length; i++) {
                slope[i] += all[copy * Shape.SQUARES + place(i, copy)];
            }
        }
        return Shapes.smooth(slope, 45); // an even push, no needles
    }
    // end::sculptor[]

    private static float[] moved(float[] distance) {
        var all = new float[COPIES * Shape.SQUARES];
        for (int copy = 0; copy < COPIES; copy++) {
            for (int i = 0; i < Shape.SQUARES; i++) {
                all[copy * Shape.SQUARES + place(i, copy)] = distance[i];
            }
            for (int i = 0; i < Shape.SQUARES; i++) { // the edge that nothing moved to
                int x = i % Shape.WIDTH - RIGHT[copy];
                int y = i / Shape.WIDTH - DOWN[copy];
                if (x < 0 || x >= Shape.WIDTH || y < 0 || y >= Shape.HEIGHT) {
                    all[copy * Shape.SQUARES + i] = distance[i];
                }
            }
        }
        return all;
    }

    private static int place(int i, int copy) {
        int x = Math.clamp(i % Shape.WIDTH + RIGHT[copy], 0, Shape.WIDTH - 1);
        int y = Math.clamp(i / Shape.WIDTH + DOWN[copy], 0, Shape.HEIGHT - 1);
        return y * Shape.WIDTH + x;
    }

    /** Grows or shrinks it all over until it is as big as it was, with the locked part in it, and inside the space for building. */
    private float[] sameArea(float[] shape) {
        float low = -6;
        float high = 6;
        float[] best = shape;
        for (int i = 0; i < 14; i++) {
            float middle = (low + high) / 2;
            best = fit(shape, middle);
            if (Shape.area(best) > area) {
                low = middle;
            } else {
                high = middle;
            }
        }
        return best;
    }

    private float[] fit(float[] shape, float shrink) {
        var result = new float[shape.length];
        for (int i = 0; i < shape.length; i++) {
            int x = i % Shape.WIDTH;
            int y = i / Shape.WIDTH;
            float outside = Math.max(Math.max(left - x, x - right + 1), Math.max(top - y, y - bottom + 1));
            result[i] = Math.max(Math.min(shape[i] + shrink, locked[i]), outside + 0.5f);
        }
        return result;
    }
}
