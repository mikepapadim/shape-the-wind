package demo.wind;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/** One wind tunnel that never stops. The shape in it may change at any time; the air finds its way around the new one. */
final class Live implements AutoCloseable {

    static final int STEPS = 40; // for each picture
    private static final int PAIRS = 5;

    private final IntArray walls = new IntArray(Air.CELLS);
    private final FloatArray speed = new FloatArray(2 * Shape.SQUARES);
    private final TornadoExecutionPlan plan;
    private boolean changed = true;

    Live() {
        var air = new FloatArray(Air.DIRECTIONS * Air.CELLS);
        var next = new FloatArray(Air.DIRECTIONS * Air.CELLS);
        Air.fill(air, Air.CELLS);
        Air.fill(next, Air.CELLS);
        var gpu = new KernelContext();
        var grid = new WorkerGrid1D(Air.CELLS);
        grid.setLocalWork(128, 1, 1);
        var small = new WorkerGrid1D(Shape.SQUARES);
        small.setLocalWork(128, 1, 1);
        var grids = new GridScheduler();
        var shape = new TaskGraph("shape").transferToDevice(DataTransferMode.FIRST_EXECUTION, air, next).transferToDevice(DataTransferMode.EVERY_EXECUTION, walls)
                .task("there", Air::blow, gpu, air, next, walls, Air.CELLS).task("back", Air::blow, gpu, next, air, walls, Air.CELLS).persistOnDevice(air, next, walls);
        grids.addWorkerGrid("shape.there", grid);
        grids.addWorkerGrid("shape.back", grid);
        var steps = new TaskGraph("steps").consumeFromDevice("shape", air, next, walls);
        for (int i = 0; i < PAIRS; i++) {
            steps.task("there" + i, Air::blow, gpu, air, next, walls, Air.CELLS).task("back" + i, Air::blow, gpu, next, air, walls, Air.CELLS);
            grids.addWorkerGrid("steps.there" + i, grid);
            grids.addWorkerGrid("steps.back" + i, grid);
        }
        steps.persistOnDevice(air, next, walls);
        var look = new TaskGraph("look").consumeFromDevice("shape", air, next, walls).task("view", Air::view, gpu, air, walls, speed, Air.CELLS, Shape.SQUARES)
                .transferToHost(DataTransferMode.EVERY_EXECUTION, speed);
        grids.addWorkerGrid("look.view", small);
        plan = new TornadoExecutionPlan(shape.snapshot(), steps.snapshot(), look.snapshot()).withGridScheduler(grids);
    }

    void put(boolean[] shape) {
        for (int i = 0; i < Air.CELLS; i++) {
            walls.set(i, shape[i] ? 1 : 0);
        }
        changed = true;
    }

    /** @return the speed along and across for each square, in units of the wind */
    float[] picture() {
        if (changed) {
            plan.withGraph(0).execute();
            changed = false;
        }
        for (int i = 0; i < STEPS / (2 * PAIRS); i++) {
            plan.withGraph(1).execute();
        }
        plan.withGraph(2).execute();
        return speed.toHeapArray();
    }

    @Override
    public void close() throws Exception {
        plan.freeDeviceMemory();
        plan.close();
    }
}
