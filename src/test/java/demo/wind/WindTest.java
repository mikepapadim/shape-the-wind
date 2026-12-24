package demo.wind;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Arrays;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import org.junit.jupiter.api.Test;

/** Needs a GPU: the wind is a TornadoVM kernel. */
class WindTest {

    private static float[] box(int left, int top, int width, int height) {
        var walls = new boolean[Air.CELLS];
        for (int i = 0; i < Air.CELLS; i++) {
            int x = i % Air.WIDTH;
            int y = i / Air.WIDTH;
            walls[i] = x >= left && x < left + width && y >= top && y < top + height;
        }
        return Shape.distance(walls);
    }

    private static float[] disc(double radius) {
        var walls = new boolean[Air.CELLS];
        for (int i = 0; i < Air.CELLS; i++) {
            walls[i] = Math.hypot(i % Air.WIDTH - 130, i / Air.WIDTH - 96) < radius;
        }
        return Shape.distance(walls);
    }

    private static float[] nothing() {
        var far = new float[Shape.SQUARES];
        Arrays.fill(far, 96);
        return far;
    }

    @Test
    void theRealAirPushesADiscAsHardAsTheBooksSay() throws Exception {
        try (var tunnels = new Tunnels(1)) {
            var result = tunnels.blow(new boolean[][] {Shape.walls(disc(12))})[0];
            double coefficient = result.drag() / 24;
            System.out.printf("drag coefficient of a disc: %.2f%n", coefficient);
            assertTrue(coefficient > 1.1 && coefficient < 1.7, "drag coefficient " + coefficient); // 1.2 to 1.4 without walls around
            assertTrue(Math.abs(result.lift()) < 0.1 * result.drag(), "lift " + result.lift());
        }
    }

    @Test
    void lessDragIsRealAndTheSizeStays() throws Exception {
        var sculptor = new Sculptor(Studio.network());
        float[] before = box(80, 72, 90, 50);
        float[] cabin = box(120, 74, 30, 46);
        for (float[] locked : new float[][] {nothing(), cabin}) {
            sculptor.begin(before, locked);
            float[] after = before;
            while (sculptor.step() < Sculptor.STEPS) {
                after = sculptor.improve();
            }
            assertEquals(Shape.area(before), Shape.area(after), 0.03f * Shape.area(before));
            for (int i = 0; i < Shape.SQUARES; i++) {
                assertTrue(locked[i] > -1 || after[i] < 0, "a part that is locked has gone");
            }
            try (var tunnels = new Tunnels(2)) {
                var real = tunnels.blow(new boolean[][] {Shape.walls(before), Shape.walls(after)});
                System.out.printf("measured: %.0f, then %.0f; the network said %.0f, then %.0f%n", real[0].drag(), real[1].drag(), sculptor.look(before).drag(), sculptor.look(after).drag());
                assertTrue(real[1].drag() < 0.7f * real[0].drag());
                assertEquals(real[1].drag(), sculptor.look(after).drag(), 0.15f * real[1].drag());
            }
        }
    }

    @Test
    void theGpuAgreesWithPlainJava() throws Exception {
        float[] shape = disc(14);
        var here = new Sculptor(Studio.network()).look(shape);
        var plain = JitnnRuntime.with(Backend.REFERENCE, () -> {
            try {
                return new Sculptor(Studio.network()).look(shape);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
        assertEquals(plain.drag(), here.drag(), 1e-2f * plain.drag());
        assertArrayEquals(plain.air(), here.air(), 2e-2f);
    }

    @Test
    void distancesAreRight() {
        float[] shape = disc(20);
        assertEquals(-9.4f, shape[48 * Shape.WIDTH + 65], 0.4f); // the middle of a square is not quite the middle of the disc
        assertEquals(10, shape[48 * Shape.WIDTH + 85], 0.6f);
        assertEquals(Math.PI * 100, Shape.area(shape), 6);
        var walls = Shape.walls(shape);
        int count = 0;
        for (boolean wall : walls) {
            count += wall ? 1 : 0;
        }
        assertEquals(Math.PI * 400, count, 25);
    }
}
