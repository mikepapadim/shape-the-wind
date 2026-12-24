package demo.wind;

import io.quarkus.runtime.Quarkus;
import io.quarkus.runtime.annotations.QuarkusMain;

@QuarkusMain
public class Main {

    public static void main(String[] args) {
        System.setProperty("tornado.device.memory", System.getenv().getOrDefault("GPU_MEMORY", "4GB"));
        Quarkus.run(args);
    }
}
