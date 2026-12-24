package demo.wind;

import java.util.ArrayList;
import java.util.List;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.Conv2d;
import ai.beestream.jitnn.nn.GroupNorm;
import ai.beestream.jitnn.nn.Linear;
import ai.beestream.jitnn.nn.Module;

/** Sees a shape and says at once how the air will move around it, and how hard the wind will push. */
final class Guess extends Module {

    /** @param air along, across and pressure for each square @param push how hard the wind pushes: ln(drag / 100), and lift / 100 */
    record Answer(Tensor air, Tensor push) {
    }

    private static final int WIDTH = Shape.WIDTH / 2; // the network works on squares of 2 x 2
    private static final int HEIGHT = Shape.HEIGHT / 2;

    // tag::guess[]
    private static final int CHANNELS = 64;
    private final Conv2d in = child(new Conv2d(4 * 5, CHANNELS, 3, 1, 1, 1));
    private final List<Layer> layers = new ArrayList<>();
    private final Conv2d wide = child(new Conv2d(CHANNELS, 2 * CHANNELS, 1, 1, 0, 2));
    private final Conv2d out = child(new Conv2d(2 * CHANNELS, 4 * 3, 1, 1, 0, 3));
    private final Linear feel = child(new Linear(2 * CHANNELS, 2 * CHANNELS, 4));
    private final Linear push = child(new Linear(2 * CHANNELS, 2, 5));

    Guess() {
        for (int i = 0; i < 5; i++) {
            layers.add(child(new Layer(10 * (i + 1))));
        }
    }

    /** @param distance to the surface, batch x 1 x 96 x 192. All steps are smooth, so there is a slope to follow back to the shape. */
    Answer look(Tensor distance) {
        int batch = distance.dim(0);
        Tensor solid = distance.mul(-2f).sigmoid();
        Tensor x = Tensor.cat(1, solid, distance.mul(1 / 4f).tanh(), distance.mul(1 / 24f).tanh(), places(batch, true), places(batch, false));
        x = in.forward(F.spaceToDepth(x, 2));
        for (Layer layer : layers) {
            x = layer.forward(x);
        }
        Tensor air = F.depthToSpace(out.forward(wide.forward(x).gelu()), 2, "DCR");
        // the push acts on the surface, so that is where to feel for it
        Tensor surface = F.avgPool2d(distance.mul(1 / 3f).square().neg().exp(), 2, 2, 0);
        Tensor near = x.mul(surface).reshape(batch, CHANNELS, HEIGHT * WIDTH).sum(2, false).mul(1 / 100f);
        Tensor all = x.reshape(batch, CHANNELS, HEIGHT * WIDTH).mean(2, false);
        return new Answer(air, push.forward(feel.forward(Tensor.cat(1, near, all)).gelu()));
    }

    /** A Fourier layer: long waves carry what happens here to the whole tunnel, a small convolution sees to the detail. */
    private static final class Layer extends Module {
        private final Waves along;
        private final Waves across;
        private final Conv2d detail;
        private final GroupNorm norm = child(new GroupNorm(8, CHANNELS, 1e-5f, true));
        private final Conv2d grow;
        private final Conv2d shrink;

        Layer(long seed) {
            along = child(new Waves(WIDTH, 24, seed));
            across = child(new Waves(HEIGHT, 16, seed + 1));
            detail = child(new Conv2d(CHANNELS, CHANNELS, 3, 1, 1, seed + 2));
            grow = child(new Conv2d(CHANNELS, 2 * CHANNELS, 1, 1, 0, seed + 3));
            shrink = child(new Conv2d(2 * CHANNELS, CHANNELS, 1, 1, 0, seed + 4));
        }

        @Override
        public Tensor forward(Tensor x) {
            Tensor y = along.forward(x).add(across.forward(x.transpose(2, 3)).transpose(2, 3)).add(detail.forward(x));
            return x.add(shrink.forward(grow.forward(norm.forward(y).gelu()).gelu()));
        }
    }

    /** Takes each line apart into waves, keeps the longest ones, mixes the channels of each wave, and puts the line together again. */
    private static final class Waves extends Module {
        private final int length;
        private final int count;
        private final Tensor apart;
        private final Tensor together;
        private final Tensor real;
        private final Tensor imaginary;

        Waves(int length, int count, long seed) {
            this.length = length;
            this.count = count;
            apart = Tensor.persistent(Tensor.of(waves(length, count, false), length, 2 * count));
            together = Tensor.persistent(Tensor.of(waves(length, count, true), 2 * count, length));
            float some = 0.5f / CHANNELS;
            real = parameter(Tensor.uniform(seed, -some, some, count, CHANNELS, CHANNELS));
            imaginary = parameter(Tensor.uniform(seed + 7, -some, some, count, CHANNELS, CHANNELS));
        }

        @Override
        public Tensor forward(Tensor x) { // batch x channels x lines x length
            int batch = x.dim(0);
            int lines = x.dim(2);
            Tensor waves = x.reshape(batch * CHANNELS * lines, length).matmul(apart).reshape(batch, CHANNELS, lines, 2, count);
            waves = waves.permute(4, 0, 2, 3, 1).reshape(count, batch * lines, 2 * CHANNELS); // for each wave: real parts, imaginary parts
            Tensor mix = Tensor.cat(1, Tensor.cat(2, real, imaginary), Tensor.cat(2, imaginary.neg(), real)); // complex numbers
            Tensor mixed = waves.matmul(mix).reshape(count, batch, lines, 2, CHANNELS).permute(1, 4, 2, 3, 0);
            return mixed.reshape(batch * CHANNELS * lines, 2 * count).matmul(together).reshape(batch, CHANNELS, lines, length);
        }
    }
    // end::guess[]

    private static float[] waves(int length, int count, boolean back) {
        var table = new float[2 * count * length];
        for (int k = 0; k < count; k++) {
            for (int i = 0; i < length; i++) {
                double angle = 2 * Math.PI * k * (i + 0.5) / length;
                float scale = (float) Math.sqrt((k == 0 ? 1.0 : 2.0) / length);
                float cos = scale * (float) Math.cos(angle);
                float sin = -scale * (float) Math.sin(angle);
                table[back ? k * length + i : i * 2 * count + k] = cos;
                table[back ? (count + k) * length + i : i * 2 * count + count + k] = sin;
            }
        }
        return table;
    }

    private static Tensor places(int batch, boolean along) {
        var values = new float[Shape.SQUARES];
        for (int i = 0; i < values.length; i++) {
            values[i] = along ? 2f * (i % Shape.WIDTH) / Shape.WIDTH - 1 : 2f * (i / Shape.WIDTH) / Shape.HEIGHT - 1;
        }
        Tensor one = Tensor.of(values, 1, 1, Shape.HEIGHT, Shape.WIDTH);
        return batch == 1 ? one : one.tile(batch, 1, 1, 1);
    }

    @Override
    public Tensor forward(Tensor distance) {
        return look(distance).air();
    }
}
