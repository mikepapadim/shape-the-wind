///usr/bin/env -S -u TORNADOVM_HOME jbang "$0" "$@" ; exit $?
//JAVA 25+
//DESCRIPTION Draw anything, and a neural network sees the wind around it and bends it into something the wind likes. Java on the GPU: Quarkus, jitNN, TornadoVM
//DEPS io.quarkus:quarkus-bom:4.0.1@pom
//DEPS io.quarkus:quarkus-rest-jackson
//DEPS io.quarkus:quarkus-websockets-next
//DEPS io.github.beehive-lab:tornado-api:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-runtime:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-drivers-cuda:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-drivers-metal:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-cublas:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-cudnn:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-mlx:8.3.1-jdk22plus
//DEPS ai.beestream:jitnn-nn:0.3.0
//SOURCES src/main/java/demo/wind/Air.java
//SOURCES src/main/java/demo/wind/Examples.java
//SOURCES src/main/java/demo/wind/Guess.java
//SOURCES src/main/java/demo/wind/Live.java
//SOURCES src/main/java/demo/wind/Main.java
//SOURCES src/main/java/demo/wind/Sculptor.java
//SOURCES src/main/java/demo/wind/Shape.java
//SOURCES src/main/java/demo/wind/Shapes.java
//SOURCES src/main/java/demo/wind/Start.java
//SOURCES src/main/java/demo/wind/Studio.java
//SOURCES src/main/java/demo/wind/StudioApi.java
//SOURCES src/main/java/demo/wind/StudioSocket.java
//SOURCES src/main/java/demo/wind/Training.java
//SOURCES src/main/java/demo/wind/Tunnels.java
//FILES META-INF/resources/app.js=src/main/resources/META-INF/resources/app.js
//FILES META-INF/resources/index.html=src/main/resources/META-INF/resources/index.html
//FILES META-INF/resources/style.css=src/main/resources/META-INF/resources/style.css
//FILES application.properties=src/main/resources/application.properties
//FILES wind.safetensors=src/main/resources/wind.safetensors
//FILES code/Air.java=src/main/java/demo/wind/Air.java
//FILES code/Guess.java=src/main/java/demo/wind/Guess.java
//FILES code/Sculptor.java=src/main/java/demo/wind/Sculptor.java
//COMPILE_OPTIONS -parameters
//RUNTIME_OPTIONS --enable-native-access=ALL-UNNAMED -XX:MaxDirectMemorySize=16g
