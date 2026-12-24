package demo.wind;

import java.awt.BasicStroke;
import java.awt.Font;
import java.awt.font.FontRenderContext;
import java.awt.geom.AffineTransform;
import java.awt.geom.Area;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Path2D;
import java.awt.geom.Rectangle2D;
import java.util.SplittableRandom;

/** All kinds of shapes to learn from: blobs, stones, wings, cars, letters, scribbles, and everything between two of them. */
final class Shapes {

    private Shapes() {
    }

    static float[] random(SplittableRandom random) {
        while (true) {
            float[] shape = distance(draw(random));
            if (random.nextDouble() < 0.4) { // halfway to something else: that is what happens when a shape changes
                float[] other = distance(draw(random));
                float share = random.nextFloat();
                for (int i = 0; i < shape.length; i++) {
                    shape[i] = (1 - share) * shape[i] + share * other[i];
                }
            }
            if (random.nextDouble() < 0.5) {
                shape = smooth(shape, 1 + random.nextInt(4));
            }
            float grow = (float) random.nextGaussian(0, 0.8);
            for (int i = 0; i < shape.length; i++) {
                int x = i % Shape.WIDTH;
                int y = i / Shape.WIDTH;
                boolean allowed = x >= Shape.LEFT && x < Shape.RIGHT && y >= Shape.TOP && y < Shape.BOTTOM;
                shape[i] = allowed ? shape[i] - grow : Math.max(shape[i], 0.6f);
            }
            float area = Shape.area(shape);
            if (area > 60 && area < 2600) {
                return Shape.distance(Shape.walls(shape));
            }
        }
    }

    static float[] smooth(float[] grid, int times) {
        float[] from = grid.clone();
        var to = new float[from.length];
        for (int t = 0; t < times; t++) {
            for (int y = 0; y < Shape.HEIGHT; y++) {
                for (int x = 0; x < Shape.WIDTH; x++) {
                    int i = y * Shape.WIDTH + x;
                    int l = x > 0 ? i - 1 : i;
                    int r = x < Shape.WIDTH - 1 ? i + 1 : i;
                    int u = y > 0 ? i - Shape.WIDTH : i;
                    int d = y < Shape.HEIGHT - 1 ? i + Shape.WIDTH : i;
                    to[i] = 0.25f * from[i] + 0.1875f * (from[l] + from[r] + from[u] + from[d]);
                }
            }
            var swap = from;
            from = to;
            to = swap;
        }
        return from;
    }

    private static float[] distance(Area area) {
        var walls = new boolean[Air.CELLS];
        var box = area.getBounds();
        for (int y = Math.max(0, 2 * box.y - 2); y < Math.min(Air.HEIGHT, 2 * (box.y + box.height) + 2); y++) {
            for (int x = Math.max(0, 2 * box.x - 2); x < Math.min(Air.WIDTH, 2 * (box.x + box.width) + 2); x++) {
                walls[y * Air.WIDTH + x] = area.contains((x + 0.5) / 2, (y + 0.5) / 2);
            }
        }
        return Shape.distance(walls);
    }

    private static Area draw(SplittableRandom random) {
        double size = 7 + 15 * random.nextDouble(); // half of the length
        var shape = switch (random.nextInt(9)) {
            case 0, 1 -> blob(random, size);
            case 2 -> new Area(new Ellipse2D.Double(-size, -size * between(random, 0.25, 1), 2 * size, 2 * size * between(random, 0.25, 1)));
            case 3 -> stone(random, size);
            case 4 -> wing(random, size * 1.5);
            case 5 -> car(random, size * 1.3);
            case 6 -> letter(random, size * 2.4);
            case 7 -> scribble(random, size);
            default -> {
                var two = blob(random, size * 0.6);
                var other = random.nextBoolean() ? stone(random, size * 0.6) : wing(random, size);
                other.transform(AffineTransform.getTranslateInstance(random.nextGaussian(0, size), random.nextGaussian(0, size * 0.7)));
                two.add(other);
                yield two;
            }
        };
        var box = shape.getBounds2D();
        var move = AffineTransform.getTranslateInstance(54 + random.nextGaussian(0, 4), 48 + random.nextGaussian(0, 3));
        double turn = random.nextDouble() < 0.5 ? random.nextGaussian(0, 0.15) : random.nextDouble(-Math.PI, Math.PI);
        move.rotate(turn);
        move.translate(-box.getCenterX(), -box.getCenterY());
        shape.transform(move);
        return shape;
    }

    private static double between(SplittableRandom random, double least, double most) {
        return least + (most - least) * random.nextDouble();
    }

    private static Area blob(SplittableRandom random, double size) {
        var path = new Path2D.Double();
        var strength = new double[7];
        var phase = new double[7];
        for (int k = 1; k < 7; k++) {
            strength[k] = random.nextGaussian(0, 0.35 / k);
            phase[k] = random.nextDouble(2 * Math.PI);
        }
        for (int i = 0; i < 90; i++) {
            double angle = i * Math.PI / 45;
            double r = 1;
            for (int k = 1; k < 7; k++) {
                r += strength[k] * Math.cos(k * angle + phase[k]);
            }
            r = size * Math.max(0.15, r) * 0.9;
            if (i == 0) {
                path.moveTo(r, 0);
            } else {
                path.lineTo(r * Math.cos(angle), r * Math.sin(angle));
            }
        }
        path.closePath();
        return new Area(path);
    }

    private static Area stone(SplittableRandom random, double size) {
        int corners = 3 + random.nextInt(5);
        var path = new Path2D.Double();
        for (int i = 0; i < corners; i++) {
            double angle = (i + between(random, -0.3, 0.3)) * 2 * Math.PI / corners;
            double r = size * between(random, 0.6, 1.2);
            if (i == 0) {
                path.moveTo(r * Math.cos(angle), r * Math.sin(angle));
            } else {
                path.lineTo(r * Math.cos(angle), r * Math.sin(angle));
            }
        }
        path.closePath();
        return new Area(path);
    }

    /** Four-digit NACA profiles, blunt front to the wind or away from it. */
    private static Area wing(SplittableRandom random, double size) {
        double thick = between(random, 0.12, 0.7);
        double bend = between(random, -0.12, 0.12);
        double length = 2 * size * Math.min(1, 0.55 / thick + 0.35);
        var path = new Path2D.Double();
        for (int side = 1; side >= -1; side -= 2) {
            for (int i = 0; i <= 40; i++) {
                double t = side > 0 ? i / 40.0 : 1 - i / 40.0;
                double half = 5 * thick * (0.2969 * Math.sqrt(t) - 0.1260 * t - 0.3516 * t * t + 0.2843 * t * t * t - 0.1036 * t * t * t * t);
                double y = 4 * bend * t * (1 - t) + side * Math.max(half, 0.008);
                if (side > 0 && i == 0) {
                    path.moveTo(0, 0);
                } else {
                    path.lineTo(t * length, y * length);
                }
            }
        }
        path.closePath();
        return new Area(path);
    }

    private static Area car(SplittableRandom random, double size) {
        double height = size * between(random, 0.3, 0.7);
        var area = new Area(new Rectangle2D.Double(-size, 0, 2 * size, height));
        double from = between(random, -0.9, 0.3) * size;
        double to = between(random, 0.35, 1) * size;
        double up = height * between(random, 0.4, 1.6);
        var cabin = new Path2D.Double();
        cabin.moveTo(from, 0.1);
        cabin.lineTo(from + up * random.nextDouble(), -up);
        cabin.lineTo(Math.max(from + up, to - up * random.nextDouble()), -up);
        cabin.lineTo(to, 0.1);
        cabin.closePath();
        area.add(new Area(cabin));
        if (random.nextBoolean()) {
            double r = height * between(random, 0.25, 0.45);
            area.add(new Area(new Ellipse2D.Double(-size * 0.7, height - r, 2 * r, 2 * r)));
            area.add(new Area(new Ellipse2D.Double(size * 0.7 - 2 * r, height - r, 2 * r, 2 * r)));
        }
        return area;
    }

    private static Area letter(SplittableRandom random, double size) {
        String all = "ABCDEFGHJKLMNOPQRSTUVWXYZ0123456789&?";
        var font = new Font(random.nextBoolean() ? Font.SANS_SERIF : Font.SERIF, Font.BOLD, 40);
        int at = random.nextInt(all.length());
        var area = new Area(font.createGlyphVector(new FontRenderContext(null, true, true), all.substring(at, at + 1)).getOutline());
        var box = area.getBounds2D();
        double scale = size / Math.max(box.getWidth(), box.getHeight());
        area.transform(AffineTransform.getScaleInstance(scale, scale));
        return area;
    }

    private static Area scribble(SplittableRandom random, double size) {
        var path = new Path2D.Double();
        path.moveTo(0, 0);
        double x = 0;
        double y = 0;
        double angle = random.nextDouble(2 * Math.PI);
        int points = 3 + random.nextInt(10);
        for (int i = 0; i < points; i++) {
            angle += random.nextGaussian(0, 0.9);
            x += size * 0.4 * Math.cos(angle);
            y += size * 0.4 * Math.sin(angle);
            path.lineTo(x, y);
        }
        return new Area(new BasicStroke((float) between(random, 3, 8), BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND).createStrokedShape(path));
    }
}
