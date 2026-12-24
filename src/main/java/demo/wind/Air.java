package demo.wind;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Air as a lattice-Boltzmann fluid. Every cell holds nine numbers: how much air stands still and how much moves to each
 * of its eight neighbours. A step gathers what the neighbours sent and lets it collide. Several tunnels lie one after the other.
 */
final class Air {

    static final int DIRECTIONS = 9;
    static final int WIDTH = 384; // cells of one tunnel
    static final int HEIGHT = 192;
    static final int CELLS = WIDTH * HEIGHT;
    static final int SUMS = 5; // along, across, pressure, push along, push across
    static final float WIND = 0.1f; // cells for each step
    static final float VISCOSITY = 0.006f;

    private static final float REST = 4f / 9f;
    private static final float SIDE = 1f / 9f;
    private static final float DIAGONAL = 1f / 36f;
    private static final float FASTEST = 0.3f; // beyond this the method is no longer valid

    private Air() {
    }

    // tag::air[]
    /** On the GPU: one thread for every cell. */
    static void blow(KernelContext gpu, FloatArray air, FloatArray next, IntArray walls, int cells) {
        int i = gpu.globalIdx;
        int x = i % WIDTH;

        // 1. gather what the neighbours sent; a wall sends our own air back
        float f0 = air.get(i);
        float f1 = from(air, walls, cells, i, 1, 0, 1, 3);
        float f2 = from(air, walls, cells, i, 0, 1, 2, 4);
        float f3 = from(air, walls, cells, i, -1, 0, 3, 1);
        float f4 = from(air, walls, cells, i, 0, -1, 4, 2);
        float f5 = from(air, walls, cells, i, 1, 1, 5, 7);
        float f6 = from(air, walls, cells, i, -1, 1, 6, 8);
        float f7 = from(air, walls, cells, i, -1, -1, 7, 5);
        float f8 = from(air, walls, cells, i, 1, -1, 8, 6);

        // 2. density and velocity
        float density = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
        float u = (f1 + f5 + f8 - f3 - f6 - f7) / density;
        float v = (f2 + f5 + f6 - f4 - f7 - f8) / density;
        boolean wall = walls.get(i) != 0;
        boolean fixed = wall || x == 0 || x == WIDTH - 1;
        if (fixed) {
            density = 1f;
        }
        if (wall) {
            u = 0f;
            v = 0f;
        } else if (x == 0) { // the fan
            u = WIND;
            v = 0f;
        }
        float speed = TornadoMath.sqrt(u * u + v * v);
        if (speed > FASTEST) {
            u *= FASTEST / speed;
            v *= FASTEST / speed;
        }

        // 3. collide: move towards the balance for this density and velocity
        float still = 1f - 1.5f * (u * u + v * v);
        float e0 = REST * density * still;
        float e1 = balance(SIDE, density, u, still);
        float e2 = balance(SIDE, density, v, still);
        float e3 = balance(SIDE, density, -u, still);
        float e4 = balance(SIDE, density, -v, still);
        float e5 = balance(DIAGONAL, density, u + v, still);
        float e6 = balance(DIAGONAL, density, v - u, still);
        float e7 = balance(DIAGONAL, density, -u - v, still);
        float e8 = balance(DIAGONAL, density, u - v, still);

        // how strongly the flow is sheared here: small whirls that the grid cannot hold become extra viscosity
        float diagonals = f5 - e5 + f6 - e6 + f7 - e7 + f8 - e8;
        float xx = f1 - e1 + f3 - e3 + diagonals;
        float yy = f2 - e2 + f4 - e4 + diagonals;
        float xy = f5 - e5 + f7 - e7 - (f6 - e6) - (f8 - e8);
        float shear = TornadoMath.sqrt(xx * xx + yy * yy + 2f * xy * xy);
        float calm = TornadoMath.max(0f, (x - 0.92f * WIDTH) / (0.08f * WIDTH)); // thicker air before the exit, so nothing echoes
        float tau = 0.5f + 3f * (VISCOSITY + 0.15f * calm);
        tau = 0.5f * (tau + TornadoMath.sqrt(tau * tau + 0.4f * shear / density));
        float keep = fixed ? 0f : 1f - 1f / tau;

        // 4. what goes to each neighbour next; the third-order terms keep fast air stable
        float xxy = density * u * u * v + keep * (2f * u * xy + v * xx);
        float xyy = density * u * v * v + keep * (2f * v * xy + u * yy);
        keep *= 4.5f;
        float both = (xx + yy) / 3f;
        next.set(i, e0 - keep * REST * both);
        next.set(cells + i, e1 + SIDE * (keep * (xx - both) - 4.5f * xyy));
        next.set(2 * cells + i, e2 + SIDE * (keep * (yy - both) - 4.5f * xxy));
        next.set(3 * cells + i, e3 + SIDE * (keep * (xx - both) + 4.5f * xyy));
        next.set(4 * cells + i, e4 + SIDE * (keep * (yy - both) + 4.5f * xxy));
        next.set(5 * cells + i, e5 + DIAGONAL * (keep * 2f * (both + xy) + 9f * (xxy + xyy)));
        next.set(6 * cells + i, e6 + DIAGONAL * (keep * 2f * (both - xy) + 9f * (xxy - xyy)));
        next.set(7 * cells + i, e7 + DIAGONAL * (keep * 2f * (both + xy) - 9f * (xxy + xyy)));
        next.set(8 * cells + i, e8 + DIAGONAL * (keep * 2f * (both - xy) - 9f * (xxy - xyy)));
    }

    /** Adds up how the air moves and how hard it pushes: every bit of air that a wall sends back pushes the wall twice. */
    static void measure(KernelContext gpu, FloatArray air, IntArray walls, FloatArray sums, int cells) {
        int i = gpu.globalIdx;
        if (walls.get(i) == 0) {
            float right = air.get(cells + i) + air.get(5 * cells + i) + air.get(8 * cells + i);
            float left = air.get(3 * cells + i) + air.get(6 * cells + i) + air.get(7 * cells + i);
            float down = air.get(2 * cells + i) + air.get(5 * cells + i) + air.get(6 * cells + i);
            float up = air.get(4 * cells + i) + air.get(7 * cells + i) + air.get(8 * cells + i);
            float density = air.get(i) + right + left + air.get(2 * cells + i) + air.get(4 * cells + i);
            sums.set(i, sums.get(i) + (right - left) / density);
            sums.set(cells + i, sums.get(cells + i) + (down - up) / density);
            sums.set(2 * cells + i, sums.get(2 * cells + i) + (density - 1f) / 3f);
            float a = push(air, walls, cells, i, 1, 0, 1);
            float b = push(air, walls, cells, i, 0, 1, 2);
            float c = push(air, walls, cells, i, -1, 0, 3);
            float d = push(air, walls, cells, i, 0, -1, 4);
            float e = push(air, walls, cells, i, 1, 1, 5);
            float f = push(air, walls, cells, i, -1, 1, 6);
            float g = push(air, walls, cells, i, -1, -1, 7);
            float h = push(air, walls, cells, i, 1, -1, 8);
            sums.set(3 * cells + i, sums.get(3 * cells + i) + 2f * (a - c + e - f - g + h));
            sums.set(4 * cells + i, sums.get(4 * cells + i) + 2f * (b - d + e + f - g - h));
        }
    }

    /** The speed of the air for the page, one number for 2 x 2 cells. */
    static void view(KernelContext gpu, FloatArray air, IntArray walls, FloatArray speed, int cells, int squares) {
        int i = gpu.globalIdx;
        if (i < squares) {
            int corner = i / (WIDTH / 2) * 2 * WIDTH + i % (WIDTH / 2) * 2;
            float u = 0f;
            float v = 0f;
            for (int k = 0; k < 4; k++) {
                int c = corner + k / 2 * WIDTH + k % 2;
                if (walls.get(c) == 0) {
                    float diagonals = air.get(5 * cells + c) - air.get(7 * cells + c);
                    float others = air.get(8 * cells + c) - air.get(6 * cells + c);
                    u += air.get(cells + c) - air.get(3 * cells + c) + diagonals + others;
                    v += air.get(2 * cells + c) - air.get(4 * cells + c) + diagonals - others;
                }
            }
            speed.set(i, u / (4f * WIND));
            speed.set(squares + i, v / (4f * WIND));
        }
    }

    /** What goes from here into a wall in that direction. */
    private static float push(FloatArray air, IntArray walls, int cells, int i, int dx, int dy, int direction) {
        int there = neighbour(i, dx, dy);
        return walls.get(there) != 0 ? air.get(direction * cells + i) : 0f;
    }

    private static float from(FloatArray air, IntArray walls, int cells, int i, int dx, int dy, int direction, int opposite) {
        int there = neighbour(i, -dx, -dy);
        return walls.get(there) != 0 ? air.get(opposite * cells + i) : air.get(direction * cells + there);
    }

    private static int neighbour(int i, int dx, int dy) {
        int tunnel = i / CELLS;
        int x = i % WIDTH;
        int y = i % CELLS / WIDTH;
        int sx = TornadoMath.min(WIDTH - 1, TornadoMath.max(0, x + dx));
        int sy = (y + dy + HEIGHT) % HEIGHT; // what leaves at the top comes back at the bottom
        return tunnel * CELLS + sy * WIDTH + sx;
    }

    private static float balance(float weight, float density, float along, float still) {
        return weight * density * (still + 3f * along + 4.5f * along * along);
    }
    // end::air[]

    /** Tunnels full of air that moves at the speed of the wind. */
    static void fill(FloatArray air, int cells) {
        for (int i = 0; i < cells; i++) {
            // not quite straight: behind a shape that is the same above and below, perfect air would take very long to find its whirls
            float across = 0.15f * WIND * (float) Math.sin(i % WIDTH * 0.05 + i / WIDTH % HEIGHT * 0.03);
            float still = 1f - 1.5f * (WIND * WIND + across * across);
            float[] start = {REST * still, balance(SIDE, 1f, WIND, still), balance(SIDE, 1f, across, still), balance(SIDE, 1f, -WIND, still), balance(SIDE, 1f, -across, still),
                    balance(DIAGONAL, 1f, WIND + across, still), balance(DIAGONAL, 1f, across - WIND, still), balance(DIAGONAL, 1f, -WIND - across, still), balance(DIAGONAL, 1f, WIND - across, still)};
            for (int direction = 0; direction < DIRECTIONS; direction++) {
                air.set(direction * cells + i, start[direction]);
            }
        }
    }
}
