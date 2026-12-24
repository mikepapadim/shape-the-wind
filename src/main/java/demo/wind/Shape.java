package demo.wind;

/**
 * A shape as the network knows it: for each square of a 192 x 96 grid, how far it is to the surface, less than zero inside. Moving the
 * surface is then as easy as adding a number.
 */
final class Shape {

    static final int WIDTH = Air.WIDTH / 2;
    static final int HEIGHT = Air.HEIGHT / 2;
    static final int SQUARES = WIDTH * HEIGHT;
    // people and the network may build here
    static final int LEFT = 22;
    static final int RIGHT = 108;
    static final int TOP = 19;
    static final int BOTTOM = 77;

    private Shape() {
    }

    /** Which cells of the wind tunnel are wall: twice as fine as the grid. */
    static boolean[] walls(float[] distance) {
        var walls = new boolean[Air.CELLS];
        for (int y = 0; y < Air.HEIGHT; y++) {
            for (int x = 0; x < Air.WIDTH; x++) {
                walls[y * Air.WIDTH + x] = at(distance, (x - 0.5f) / 2, (y - 0.5f) / 2) < 0;
            }
        }
        return walls;
    }

    private static float at(float[] grid, float x, float y) {
        int left = Math.clamp((int) Math.floor(x), 0, WIDTH - 2);
        int top = Math.clamp((int) Math.floor(y), 0, HEIGHT - 2);
        float u = Math.clamp(x - left, 0f, 1f);
        float v = Math.clamp(y - top, 0f, 1f);
        int i = top * WIDTH + left;
        return (1 - v) * ((1 - u) * grid[i] + u * grid[i + 1]) + v * ((1 - u) * grid[i + WIDTH] + u * grid[i + WIDTH + 1]);
    }

    /** The distances for walls that are given, in squares of the grid. */
    static float[] distance(boolean[] walls) {
        float[] outside = squared(walls, true);
        float[] inside = squared(walls, false);
        var result = new float[SQUARES];
        for (int y = 0; y < HEIGHT; y++) {
            for (int x = 0; x < WIDTH; x++) {
                float sum = 0;
                for (int k = 0; k < 4; k++) {
                    int i = (2 * y + k / 2) * Air.WIDTH + 2 * x + k % 2;
                    sum += walls[i] ? 0.5f - (float) Math.sqrt(inside[i]) : (float) Math.sqrt(outside[i]) - 0.5f;
                }
                result[y * WIDTH + x] = Math.clamp(sum / 8, -96f, 96f);
            }
        }
        return result;
    }

    /** Squared distance to the nearest cell that is (or is not) wall; Felzenszwalb and Huttenlocher's method. */
    private static float[] squared(boolean[] walls, boolean to) {
        var result = new float[Air.CELLS];
        for (int i = 0; i < result.length; i++) {
            result[i] = walls[i] == to ? 0 : 1e9f;
        }
        for (int x = 0; x < Air.WIDTH; x++) {
            line(result, x, Air.WIDTH, Air.HEIGHT);
        }
        for (int y = 0; y < Air.HEIGHT; y++) {
            line(result, y * Air.WIDTH, 1, Air.WIDTH);
        }
        return result;
    }

    private static void line(float[] f, int from, int step, int n) {
        var start = new double[n + 1];
        var root = new int[n];
        var value = new float[n];
        for (int i = 0; i < n; i++) {
            value[i] = f[from + i * step];
        }
        int k = 0;
        start[0] = Double.NEGATIVE_INFINITY;
        start[1] = Double.POSITIVE_INFINITY;
        for (int q = 1; q < n; q++) {
            double s = meet(value, q, root[k]);
            while (s <= start[k]) {
                k--;
                s = meet(value, q, root[k]);
            }
            k++;
            root[k] = q;
            start[k] = s;
            start[k + 1] = Double.POSITIVE_INFINITY;
        }
        k = 0;
        for (int q = 0; q < n; q++) {
            while (start[k + 1] < q) {
                k++;
            }
            f[from + q * step] = (float) (q - root[k]) * (q - root[k]) + value[root[k]];
        }
    }

    private static double meet(float[] f, int q, int r) {
        return ((double) f[q] + (double) q * q - f[r] - (double) r * r) / (2.0 * q - 2.0 * r);
    }

    /** How many squares it covers. */
    static float area(float[] distance) {
        float sum = 0;
        for (float d : distance) {
            sum += Math.clamp(0.5f - d, 0f, 1f);
        }
        return sum;
    }
}
