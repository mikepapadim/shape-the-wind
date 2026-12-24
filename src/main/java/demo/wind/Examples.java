package demo.wind;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.SplittableRandom;
import java.util.function.IntFunction;
import java.util.stream.IntStream;

/** Shapes and what the real physics says about them, in a file, in half precision. */
final class Examples {

    /** distance, along, across, pressure for each square; then drag and lift. */
    static final int RECORD = 4 * Shape.SQUARES * Short.BYTES + 2 * Float.BYTES;
    private static final int TOGETHER = 32;

    private Examples() {
    }

    static void make(Path file, int count, long seed) throws Exception {
        make(file, count, i -> Shapes.random(new SplittableRandom(seed * 1_000_003 + i)));
    }

    /** Goes on where it stopped. */
    static void make(Path file, int count, IntFunction<float[]> shapes) throws Exception {
        Files.createDirectories(file.getParent());
        try (var out = FileChannel.open(file, StandardOpenOption.CREATE, StandardOpenOption.WRITE); var tunnels = new Tunnels(TOGETHER)) {
            int done = (int) (out.size() / RECORD);
            out.truncate((long) done * RECORD);
            out.position(out.size());
            long start = System.nanoTime();
            for (int first = done; first < count; first += TOGETHER) {
                int from = first;
                var batch = IntStream.range(from, Math.min(count, from + TOGETHER)).parallel().mapToObj(shapes).toArray(float[][]::new);
                var results = tunnels.blow(IntStream.range(0, batch.length).parallel().mapToObj(i -> Shape.walls(batch[i])).toArray(boolean[][]::new));
                var records = IntStream.range(0, batch.length).parallel().mapToObj(i -> pack(batch[i], results[i])).toArray(ByteBuffer[]::new);
                for (var one : records) {
                    while (one.hasRemaining()) {
                        out.write(one);
                    }
                }
                int now = from + batch.length;
                if (from / TOGETHER % 20 == 0) {
                    System.out.printf("%,d of %,d shapes, %.1f a second%n", now, count, (now - done) / ((System.nanoTime() - start) / 1e9));
                }
            }
        }
    }

    private static ByteBuffer pack(float[] distance, Tunnels.Result result) {
        var buffer = ByteBuffer.allocate(RECORD).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : distance) {
            buffer.putShort(Float.floatToFloat16(value));
        }
        for (float value : halve(result.mean())) {
            buffer.putShort(Float.floatToFloat16(value));
        }
        return buffer.putFloat(result.drag()).putFloat(result.lift()).flip();
    }

    /** Three layers of the wind tunnel, on the grid of the network. */
    static float[] halve(float[] fine) {
        var coarse = new float[3 * Shape.SQUARES];
        for (int layer = 0; layer < 3; layer++) {
            for (int y = 0; y < Shape.HEIGHT; y++) {
                for (int x = 0; x < Shape.WIDTH; x++) {
                    int i = layer * Air.CELLS + 2 * y * Air.WIDTH + 2 * x;
                    coarse[(layer * Shape.HEIGHT + y) * Shape.WIDTH + x] = (fine[i] + fine[i + 1] + fine[i + Air.WIDTH] + fine[i + Air.WIDTH + 1]) / 4;
                }
            }
        }
        return coarse;
    }

    static ByteBuffer read(FileChannel file, long number) throws IOException {
        var buffer = ByteBuffer.allocate(RECORD).order(ByteOrder.LITTLE_ENDIAN);
        long at = number * RECORD;
        while (buffer.hasRemaining()) {
            if (file.read(buffer, at + buffer.position()) < 0) {
                throw new IOException("the file ends early");
            }
        }
        return buffer.flip();
    }
}
