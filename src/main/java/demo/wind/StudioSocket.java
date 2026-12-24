package demo.wind;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Consumer;

import io.quarkus.websockets.next.OnBinaryMessage;
import io.quarkus.websockets.next.OnClose;
import io.quarkus.websockets.next.OnOpen;
import io.quarkus.websockets.next.WebSocket;
import io.quarkus.websockets.next.WebSocketConnection;
import io.vertx.core.buffer.Buffer;
import jakarta.inject.Inject;

/** Shapes in, wind out. The page that sent the last shape has the tunnel. */
@WebSocket(path = "/tunnel")
public class StudioSocket {

    private static final Map<String, Consumer<byte[]>> PAGES = new ConcurrentHashMap<>();

    @Inject
    Studio studio;

    @OnOpen
    void open(WebSocketConnection page) {
        PAGES.put(page.id(), answer -> page.sendBinary(Buffer.buffer(answer)).subscribe().with(done -> { }, failed -> { }));
    }

    @OnClose
    void close(WebSocketConnection page) {
        studio.leave(PAGES.remove(page.id()));
    }

    @OnBinaryMessage
    void shape(Buffer message, WebSocketConnection page) {
        studio.ask(message.getBytes(), PAGES.get(page.id()));
    }
}
