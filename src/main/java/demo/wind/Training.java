package demo.wind;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.SplittableRandom;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.stream.IntStream;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.io.StateDict;
import ai.beestream.jitnn.nn.optim.Adam;
import ai.beestream.jitnn.nn.optim.LRScheduler;

/** Trains the network on the GPU, from random weights to wind.safetensors. Not needed to run the demo. */
final class Training {

    private static final int BATCH = 32;
    private static final int EVERY = 20; // steps between looks at the weights, for their average
    static final int HIDDEN = 512; // the last shapes of the first file are never trained on

    private Training() {
    }

    private record Batch(float[] distance, float[] air, float[] weight, float[] push) {
    }

    /** One file of examples; the numbers from {@code first} to {@code count} are for training. */
    private record Source(FileChannel file, int count) {
    }

    static void run(List<Path> files, Path before, int steps, float speed, Path result) throws Exception {
        var sources = new java.util.ArrayList<Source>();
        for (Path file : files) {
            int count = (int) (Files.size(file) / Examples.RECORD);
            sources.add(new Source(FileChannel.open(file), sources.isEmpty() ? count - HIDDEN : count));
        }
        int all = sources.stream().mapToInt(Source::count).sum();
        var network = new Guess();
        if (before != null) {
            load(network, before);
        }
        var weights = network.parameters();
        var optimizer = Adam.adamW(weights, speed, 0.01f);
        var rate = LRScheduler.warmupCosine(optimizer, Math.min(500, steps / 10), steps, 0.01f);
        System.out.printf("%,d parameters, %,d shapes, %,d steps%n", network.parameterCount(), all, steps);

        var ready = new ArrayBlockingQueue<Batch>(16);
        for (int thread = 0; thread < 6; thread++) {
            var random = new SplittableRandom(42 + thread);
            Thread.ofPlatform().daemon().start(() -> {
                while (true) {
                    try {
                        ready.put(batch(sources, all, random));
                    } catch (InterruptedException | IOException e) {
                        return;
                    }
                }
            });
        }

        float[][] average = null;
        double sum = 0;
        double sumPush = 0;
        long start = System.nanoTime();
        int report = Math.max(1, Math.min(500, steps / 5));
        for (int step = 1; step <= steps; step++) {
            Batch batch = ready.take();
            var guess = network.look(field(batch.distance, 1));
            Tensor wrong = guess.air().sub(field(batch.air, 3)).square().mul(field(batch.weight, 1)).mean();
            Tensor push = F.mseLoss(guess.push(), Tensor.of(batch.push, BATCH, 2));
            Tensor loss = wrong.add(push.mul(0.3f));
            loss.backward();
            optimizer.clipGradNorm(1f);
            optimizer.step();
            sum += loss.item();
            optimizer.zeroGrad();
            rate.step();
            if (step % EVERY == 0 && step >= steps / 4) {
                average = blend(average, weights, 0.98f);
            }
            if (step % report == 0) {
                System.out.printf("step %,d: loss %.5f, %.1f ms a step%n", step, sum / report, (System.nanoTime() - start) / 1e6 / report);
                sum = 0;
                start = System.nanoTime();
            }
        }
        save(average, weights, result);
        System.out.println("saved " + result.toAbsolutePath());
        for (int i = 0; average != null && i < average.length; i++) {
            weights.get(i).copyFrom(average[i]);
        }
        test(network, files.getFirst());
    }

    private static Tensor field(float[] values, int layers) {
        return Tensor.of(values, values.length / layers / Shape.SQUARES, layers, Shape.HEIGHT, Shape.WIDTH);
    }

    private static Batch batch(List<Source> sources, int all, SplittableRandom random) throws IOException {
        var batch = new Batch(new float[BATCH * Shape.SQUARES], new float[3 * BATCH * Shape.SQUARES], new float[BATCH * Shape.SQUARES], new float[2 * BATCH]);
        for (int i = 0; i < BATCH; i++) {
            int number = random.nextInt(all);
            int file = 0;
            while (number >= sources.get(file).count) {
                number -= sources.get(file++).count;
            }
            unpack(Examples.read(sources.get(file).file, number), batch, i, random.nextBoolean());
        }
        return batch;
    }

    /** @param mirror upside down: the same physics, a new example */
    private static void unpack(ByteBuffer record, Batch batch, int i, boolean mirror) {
        int n = Shape.SQUARES;
        for (int k = 0; k < n; k++) {
            int from = mirror ? (Shape.HEIGHT - 1 - k / Shape.WIDTH) * Shape.WIDTH + k % Shape.WIDTH : k;
            float distance = Float.float16ToFloat(record.getShort(2 * from));
            batch.distance[i * n + k] = distance;
            boolean solid = distance < 0;
            for (int layer = 0; layer < 3; layer++) {
                float value = solid ? 0 : Float.float16ToFloat(record.getShort(2 * ((layer + 1) * n + from)));
                batch.air[(3 * i + layer) * n + k] = scale(layer) * (layer == 1 && mirror ? -value : value);
            }
            batch.weight[i * n + k] = solid ? 0.1f : 1 + 3 * (float) Math.exp(-distance / 6);
        }
        batch.push[2 * i] = (float) Math.log(Math.max(1, record.getFloat(Examples.RECORD - 8)) / 100);
        batch.push[2 * i + 1] = (mirror ? -1 : 1) * record.getFloat(Examples.RECORD - 4) / 100;
    }

    /** Pressure differs more than speed. */
    static float scale(int layer) {
        return layer == 2 ? 0.5f : 1f;
    }

    /** How far off is it for shapes that it has not seen? */
    static void test(Guess network, Path file) throws Exception {
        try (var in = FileChannel.open(file)) {
            int count = (int) (in.size() / Examples.RECORD);
            double wrong = 0;
            double size = 0;
            var off = new double[HIDDEN];
            var real = new double[HIDDEN];
            var said = new double[HIDDEN];
            var batch = new Batch(new float[BATCH * Shape.SQUARES], new float[3 * BATCH * Shape.SQUARES], new float[BATCH * Shape.SQUARES], new float[2 * BATCH]);
            for (int first = 0; first < HIDDEN; first += BATCH) {
                for (int i = 0; i < BATCH; i++) {
                    unpack(Examples.read(in, count - HIDDEN + first + i), batch, i, false);
                }
                float[] air;
                float[] push;
                try (var scope = Grad.inferenceScope()) {
                    var guess = network.look(field(batch.distance, 1));
                    Grad.keep(guess.air());
                    Grad.keep(guess.push());
                    JitnnRuntime.sync(guess.air(), guess.push());
                    air = guess.air().toFloatArray();
                    push = guess.push().toFloatArray();
                }
                for (int i = 0; i < BATCH; i++) {
                    for (int k = 0; k < Shape.SQUARES; k++) {
                        if (batch.distance[i * Shape.SQUARES + k] >= 0) {
                            for (int layer = 0; layer < 2; layer++) {
                                int at = (3 * i + layer) * Shape.SQUARES + k;
                                double wind = layer == 0 ? 1 : 0;
                                wrong += Math.pow(air[at] - batch.air[at], 2);
                                size += Math.pow(batch.air[at] - wind, 2);
                            }
                        }
                    }
                    real[first + i] = Math.exp(batch.push[2 * i]);
                    said[first + i] = Math.exp(push[2 * i]);
                    off[first + i] = Math.abs(said[first + i] / real[first + i] - 1);
                }
            }
            java.util.Arrays.sort(off);
            System.out.printf("%d new shapes: the air is off by %.1f%% of what the shape changes; the drag by %.1f%% (median), %.1f%% (9 of 10 are better)%n", HIDDEN, 100 * Math.sqrt(wrong / size), 100 * off[HIDDEN / 2],
                    100 * off[HIDDEN * 9 / 10]);
        }
    }

    private static float[][] blend(float[][] average, List<Tensor> weights, float keep) {
        var now = weights.stream().map(Tensor::toFloatArray).toArray(float[][]::new);
        if (average == null) {
            return now;
        }
        IntStream.range(0, now.length).parallel().forEach(i -> {
            for (int k = 0; k < now[i].length; k++) {
                average[i][k] = keep * average[i][k] + (1 - keep) * now[i][k];
            }
        });
        return average;
    }

    /** In half precision: half the size, and no visible difference. */
    private static void save(float[][] average, List<Tensor> weights, Path file) throws IOException {
        var values = average == null ? blend(null, weights, 0) : average; // all of them before the first new tensor, which may take over a buffer
        var state = new StateDict();
        for (int i = 0; i < weights.size(); i++) {
            state.put("weights." + i, Tensor.of(values[i].clone(), weights.get(i).shape().dims()).half());
        }
        state.save(file);
    }

    static void load(Guess network, Path file) throws IOException {
        var state = StateDict.load(file);
        var weights = network.parameters();
        for (int i = 0; i < weights.size(); i++) {
            weights.get(i).copyFrom(state.tensor("weights." + i).toFloatArray());
        }
    }
}
