package demo.wind;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Map;

import io.quarkus.runtime.Quarkus;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.event.Observes;
import jakarta.inject.Inject;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.Path;
import org.eclipse.microprofile.config.inject.ConfigProperty;
import org.jboss.logging.Logger;

@Path("/api")
public class StudioApi {

    public record Server(String version, int java, long pid, long startMillis, long gpuMillis, boolean aotCache) {
    }

    private static volatile long startMillis;

    @Inject
    Studio studio;

    @ConfigProperty(name = "quarkus.http.port")
    int port;

    void started(@Observes StartupEvent event) {
        startMillis = Start.millis();
        var log = Logger.getLogger("Quarkus");
        log.infof("Quarkus %s is running on Java %d, started in %d ms", server().version(), server().java(), startMillis);
        log.infof("open http://localhost:%d", port);
    }

    @GET
    @Path("/server")
    public Server server() {
        return new Server(Quarkus.class.getPackage().getImplementationVersion(), Runtime.version().feature(), ProcessHandle.current().pid(), startMillis, studio.gpuMillis(), Start.AOT_CACHE);
    }

    @GET
    @Path("/status")
    public Studio.Status status() {
        return studio.status();
    }

    /** The code that the page shows. */
    @GET
    @Path("/code")
    public Map<String, String> code() throws IOException {
        return Map.of("sculptor", source("Sculptor", "sculptor"), "air", source("Air", "air"), "guess", source("Guess", "guess"));
    }

    /** The part of a source file between two marks. */
    private static String source(String file, String part) throws IOException {
        try (var in = StudioApi.class.getResourceAsStream("/code/" + file + ".java")) {
            String source = new String(in.readAllBytes(), StandardCharsets.UTF_8);
            source = source.substring(source.indexOf('\n', source.indexOf("// tag::" + part)) + 1, source.indexOf("// end::" + part));
            return source.stripTrailing().stripIndent();
        }
    }
}
