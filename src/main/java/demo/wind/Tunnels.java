package demo.wind;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/** The real physics: blows air at several shapes at once and measures what it does, on average. */
final class Tunnels implements AutoCloseable {

    static final int WARM_UP = 9000; // steps until the first air has left and the whirls are regular
    static final int MEASURED = 9000;
    private static final int PAIRS = 5; // ten steps for each look

    /** @param mean along, across and pressure of each cell @param drag,lift the push on the whole shape, in units of WIND^2 / 2 x one cell */
    record Result(float[] mean, float drag, float lift) {
    }

    private final int tunnels;
    private final int cells;
    private final FloatArray air;
    private final FloatArray next;
    private final IntArray walls;
    private final FloatArray sums;
    private final TornadoExecutionPlan plan;

    Tunnels(int tunnels) {
        this.tunnels = tunnels;
        cells = tunnels * Air.CELLS;
        air = new FloatArray(Air.DIRECTIONS * cells);
        next = new FloatArray(Air.DIRECTIONS * cells);
        walls = new IntArray(cells);
        sums = new FloatArray(Air.SUMS * cells);
        Air.fill(air, cells);
        Air.fill(next, cells);
        var gpu = new KernelContext();
        var grid = new WorkerGrid1D(cells);
        grid.setLocalWork(128, 1, 1);
        var grids = new GridScheduler();
        var load = new TaskGraph("load").transferToDevice(DataTransferMode.EVERY_EXECUTION, air, next, walls, sums)
                .task("first", Air::blow, gpu, air, next, walls, cells).task("second", Air::blow, gpu, next, air, walls, cells)
                .persistOnDevice(air, next, walls, sums);
        grids.addWorkerGrid("load.first", grid);
        grids.addWorkerGrid("load.second", grid);
        var warm = new TaskGraph("warm").consumeFromDevice("load", air, next, walls);
        steps(warm, "warm", gpu, grids, grid);
        warm.persistOnDevice(air, next, walls);
        var look = new TaskGraph("look").consumeFromDevice("load", air, next, walls, sums);
        steps(look, "look", gpu, grids, grid);
        look.task("measure", Air::measure, gpu, air, walls, sums, cells).persistOnDevice(air, next, walls, sums);
        grids.addWorkerGrid("look.measure", grid);
        var fetch = new TaskGraph("fetch").consumeFromDevice("load", air, next, walls, sums);
        fetch.task("last", Air::measure, gpu, air, walls, sums, cells).transferToHost(DataTransferMode.EVERY_EXECUTION, sums);
        grids.addWorkerGrid("fetch.last", grid);
        plan = new TornadoExecutionPlan(load.snapshot(), warm.snapshot(), look.snapshot(), fetch.snapshot()).withGridScheduler(grids);
    }

    private void steps(TaskGraph graph, String name, KernelContext gpu, GridScheduler grids, WorkerGrid1D grid) {
        for (int i = 0; i < PAIRS; i++) {
            graph.task("there" + i, Air::blow, gpu, air, next, walls, cells);
            graph.task("back" + i, Air::blow, gpu, next, air, walls, cells);
            grids.addWorkerGrid(name + ".there" + i, grid);
            grids.addWorkerGrid(name + ".back" + i, grid);
        }
    }

    private int shapes;
    private int turns;

    /** @param shapes at most as many as there are tunnels; true is wall */
    Result[] blow(boolean[][] shapes) {
        begin(shapes);
        while (!advance()) {
            Thread.onSpinWait();
        }
        return finish();
    }

    void begin(boolean[][] shapes) {
        this.shapes = shapes.length;
        turns = 0;
        walls.init(0);
        for (int t = 0; t < shapes.length; t++) {
            for (int i = 0; i < Air.CELLS; i++) {
                walls.set(t * Air.CELLS + i, shapes[t][i] ? 1 : 0);
            }
        }
        sums.init(0);
        plan.withGraph(0).execute();
    }

    /** Ten steps. @return true when all is measured */
    boolean advance() {
        plan.withGraph(turns < WARM_UP / (2 * PAIRS) ? 1 : 2).execute();
        turns++;
        return turns == (WARM_UP + MEASURED) / (2 * PAIRS);
    }

    double done() {
        return turns * 2.0 * PAIRS / (WARM_UP + MEASURED);
    }

    Result[] finish() {
        plan.withGraph(3).execute();
        int looks = MEASURED / (2 * PAIRS) + 1;
        var results = new Result[shapes];
        for (int t = 0; t < shapes; t++) {
            var mean = new float[3 * Air.CELLS];
            double drag = 0;
            double lift = 0;
            for (int i = 0; i < Air.CELLS; i++) {
                int at = t * Air.CELLS + i;
                mean[i] = sums.get(at) / looks / Air.WIND;
                mean[Air.CELLS + i] = sums.get(cells + at) / looks / Air.WIND;
                mean[2 * Air.CELLS + i] = sums.get(2 * cells + at) / looks / (Air.WIND * Air.WIND / 2);
                drag += sums.get(3 * cells + at);
                lift += sums.get(4 * cells + at);
            }
            double unit = looks * Air.WIND * Air.WIND / 2;
            results[t] = new Result(mean, (float) (drag / unit), (float) (lift / unit));
        }
        return results;
    }

    @Override
    public void close() throws Exception {
        plan.freeDeviceMemory();
        plan.close();
    }
}
