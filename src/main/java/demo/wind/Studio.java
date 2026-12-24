package demo.wind;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import io.quarkus.runtime.ShutdownEvent;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.event.Observes;
import org.jboss.logging.Logger;

/** One thread for the GPU. The network answers first; what is left of the time belongs to the real air. */
@ApplicationScoped
public class Studio {

    private static final Logger LOG = Logger.getLogger("Wind");
    static final int HEAD = 8;
    static final int BITS = Air.CELLS / 8;
    static final int CHANGED = 0;
    static final int IMPROVE = 1;
    static final int STOP = 2;
    // what an answer is about
    private static final int GUESS = 0;
    private static final int AIR = 1;
    private static final int MORPH = 2;
    private static final int MEASURED = 3;
    private static final int BEST = 4;
    private static final int TUNNELS = 8;
    private static final int EVERY = Sculptor.STEPS / (TUNNELS - 1) + 1; // steps between two shapes that are measured

    public record Status(boolean ready, String problem, String device) {
    }

    /** @param gone the page has left */
    private record Question(byte[] message, Consumer<byte[]> page, boolean gone) {
    }

    private final LinkedBlockingQueue<Question> questions = new LinkedBlockingQueue<>();
    private volatile Status status = new Status(false, "", "");
    private volatile long gpuMillis;
    private volatile boolean open = true;
    private Thread thread;

    // the page that has the tunnel, and its shape; all this belongs to the thread
    private Consumer<byte[]> page;
    private int number;
    private float[] shape;
    private boolean sculpting;
    private boolean checking;
    private boolean comparing; // several shapes on the way to a better one, not just the one on the page
    private long quietSince;
    private final ArrayList<float[]> stops = new ArrayList<>();
    private final ArrayList<Float> guesses = new ArrayList<>();

    void start(@Observes StartupEvent event) {
        thread = Thread.ofPlatform().name("wind").daemon().start(() -> {
            try {
                work();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (Throwable e) { // TornadoVM reports a missing GPU as an Error
                LOG.error("the wind has stopped", e);
                status = new Status(false, String.valueOf(e.getMessage()), "");
            }
        });
    }

    void stop(@Observes ShutdownEvent event) throws InterruptedException {
        open = false;
        if (thread != null) {
            thread.join(2000);
        }
    }

    static Guess network() throws IOException {
        var file = Files.createTempFile("wind", ".safetensors");
        try (var in = Studio.class.getResourceAsStream("/wind.safetensors")) {
            Files.copy(in, file, StandardCopyOption.REPLACE_EXISTING);
            var network = new Guess();
            Training.load(network, file);
            return network;
        } finally {
            Files.deleteIfExists(file);
        }
    }

    private void work() throws Exception {
        long begin = System.nanoTime();
        var sculptor = new Sculptor(network());
        try (var live = new Live(); var tunnels = new Tunnels(TUNNELS)) {
            var nothing = new float[Shape.SQUARES];
            Arrays.fill(nothing, 96); // compiles everything for the GPU; later shapes replay it
            var ball = new float[Shape.SQUARES];
            for (int i = 0; i < ball.length; i++) {
                ball[i] = (float) Math.hypot(i % Shape.WIDTH - 60, i / Shape.WIDTH - 48) - 12;
            }
            sculptor.look(ball);
            sculptor.begin(ball, nothing);
            sculptor.improve();
            live.picture();
            String device = JitnnRuntime.backend() != Backend.TORNADO ? "CPU, slowly: jitNN found no GPU" : JitnnRuntime.onMetal() ? "GPU (Metal)" : JitnnRuntime.onCuda() ? "GPU (CUDA)" : "GPU";
            gpuMillis = Start.millis();
            LOG.infof("the network and the wind are on the %s after %d ms", device, (System.nanoTime() - begin) / 1_000_000);
            status = new Status(true, "", device);
            long nextPicture = 0;
            while (open) {
                var question = questions.poll(page == null ? 200 : 0, TimeUnit.MILLISECONDS);
                if (question != null) {
                    if (question.gone) {
                        page = page == question.page ? null : page;
                    } else {
                        hear(question, sculptor, live);
                    }
                    continue;
                }
                if (page == null) {
                    continue;
                }
                long now = System.nanoTime();
                if (sculpting) {
                    sculpt(sculptor, live, tunnels);
                } else if (!checking && quietSince != 0 && now - quietSince > 250_000_000) {
                    quietSince = 0;
                    comparing = false;
                    checking = true;
                    tunnels.begin(new boolean[][] {Shape.walls(shape)});
                }
                if (checking) {
                    measure(sculptor, live, tunnels);
                }
                if (now >= nextPicture) {
                    nextPicture = now + 32_000_000;
                    float[] air = live.picture();
                    send(AIR, 0, 0, 0, checking ? (float) tunnels.done() : 1, (System.nanoTime() - now) / 1e6f, air);
                } else if (!checking && !sculpting) {
                    Thread.sleep(1);
                }
            }
        }
    }

    private void hear(Question question, Sculptor sculptor, Live live) {
        var message = ByteBuffer.wrap(question.message).order(ByteOrder.LITTLE_ENDIAN);
        page = question.page;
        number = message.getInt();
        int kind = message.getInt();
        if (kind == STOP) {
            sculpting = false;
            quietSince = System.nanoTime();
            return;
        }
        checking = false;
        sculpting = false;
        boolean[] walls = bits(message);
        shape = Shape.distance(walls);
        if (kind == IMPROVE) {
            sculptor.begin(shape, Shape.distance(bits(message)));
            stops.clear();
            guesses.clear();
            sculpting = true;
            quietSince = 0;
        } else {
            quietSince = System.nanoTime();
        }
        live.put(walls);
        guess(GUESS, 0, sculptor);
    }

    private float guess(int kind, int step, Sculptor sculptor) {
        long start = System.nanoTime();
        var look = sculptor.look(shape);
        float size = size(shape);
        send(kind, look.drag() / size, look.lift() / size, step, Shape.area(shape), (System.nanoTime() - start) / 1e6f, shape, look.air());
        return look.drag() / size;
    }

    private void sculpt(Sculptor sculptor, Live live, Tunnels tunnels) {
        if (sculptor.step() % EVERY == 0) {
            keep(sculptor);
        }
        shape = sculptor.improve();
        live.put(Shape.walls(shape));
        guess(MORPH, sculptor.step(), sculptor);
        if (sculptor.step() == Sculptor.STEPS) {
            keep(sculptor);
            sculpting = false;
            comparing = true;
            checking = true;
            tunnels.begin(stops.stream().map(Shape::walls).toArray(boolean[][]::new));
        }
    }

    private void keep(Sculptor sculptor) {
        stops.add(shape);
        guesses.add(sculptor.look(shape).drag() / size(shape));
    }

    /** The network may be wrong, so the last word belongs to the real air. */
    private void measure(Sculptor sculptor, Live live, Tunnels tunnels) {
        boolean ready = false;
        for (int i = 0; i < 20 && !ready; i++) {
            ready = tunnels.advance();
        }
        if (!ready) {
            return;
        }
        checking = false;
        var results = tunnels.finish();
        if (!comparing) {
            send(MEASURED, results[0].drag() / size(shape), results[0].lift() / size(shape), 0, 0, 0);
            return;
        }
        var table = new float[2 * results.length];
        int best = 0;
        for (int i = 0; i < results.length; i++) {
            table[2 * i] = guesses.get(i);
            table[2 * i + 1] = results[i].drag() / size(stops.get(i));
            best = table[2 * i + 1] < table[2 * best + 1] ? i : best;
        }
        shape = stops.get(best);
        live.put(Shape.walls(shape));
        guess(BEST, best * EVERY, sculptor);
        send(MEASURED, table[2 * best + 1], results[best].lift() / size(shape), best, results.length, 0, table);
    }

    /** Drag is given for the size of the shape: large things may push more. */
    private static float size(float[] shape) {
        return (float) Math.sqrt(4 * Math.max(1, Shape.area(shape)));
    }

    private static boolean[] bits(ByteBuffer message) {
        var walls = new boolean[Air.CELLS];
        for (int i = 0; i < walls.length; i += 8) {
            byte eight = message.get();
            for (int k = 0; k < 8; k++) {
                int x = (i + k) % Air.WIDTH / 2;
                int y = (i + k) / Air.WIDTH / 2;
                walls[i + k] = (eight >> k & 1) != 0 && x >= Shape.LEFT && x < Shape.RIGHT && y >= Shape.TOP && y < Shape.BOTTOM;
            }
        }
        return walls;
    }

    /** Eight numbers of four bytes, then fields as numbers of two bytes, in units of 1/256. */
    private void send(int kind, float drag, float lift, int step, float more, float millis, float[]... fields) {
        int all = Arrays.stream(fields).mapToInt(f -> f.length).sum();
        var answer = ByteBuffer.allocate(32 + 2 * all).order(ByteOrder.LITTLE_ENDIAN);
        answer.putInt(kind).putInt(number).putFloat(drag).putFloat(lift).putInt(step).putFloat(more).putFloat(millis).putInt(0);
        for (float[] field : fields) {
            for (float value : field) {
                answer.putShort((short) Math.clamp(Math.round(256 * value), -32768, 32767));
            }
        }
        try {
            page.accept(answer.array());
        } catch (RuntimeException e) { // that page has gone
            LOG.debug("nobody waits for this answer", e);
        }
    }

    boolean ask(byte[] message, Consumer<byte[]> page) {
        boolean right = message.length == HEAD || message.length == HEAD + BITS || message.length == HEAD + 2 * BITS;
        return right && questions.offer(new Question(message, page, false));
    }

    void leave(Consumer<byte[]> page) {
        questions.offer(new Question(null, page, true));
    }

    /** From the start of the JVM to the first result; 0 until then. */
    long gpuMillis() {
        return gpuMillis;
    }

    Status status() {
        return status;
    }
}
