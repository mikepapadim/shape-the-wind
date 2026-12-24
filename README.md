# Shape the Wind

Draw anything, and see the wind around it at once. Press **Less drag**, and your drawing bends itself into something the wind likes. Then the real physics checks it.

It is all Java, in one process, and all of it is made here: a wind tunnel as a [TornadoVM](https://github.com/beehive-lab/TornadoVM) kernel, 12,000 shapes that were blown on in it, and a neural network in [jitNN](https://github.com/beestream-ai/jitNN) that learned from them. A [Quarkus](https://quarkus.io) server puts it on a page.

![A van becomes a streamlined body with 70% less drag; then a drawn squiggle does the same](media/shape-the-wind.gif)

[The same as a video](media/shape-the-wind.mp4)

## Run it

With [JBang](https://www.jbang.dev), without cloning anything:

```bash
jbang wind@mikepapadim/shape-the-wind
```

Or from a clone:

```bash
git clone https://github.com/mikepapadim/shape-the-wind && cd shape-the-wind
jbang wind
```

Then open http://localhost:8097. The network is part of the program, 3.9 MB. TornadoVM comes from Maven Central; there is no SDK to install.

You need Linux x86-64, an NVIDIA GPU and its driver, and the CUDA toolkit 12.6 or newer. JBang fetches JDK 25 if you do not have it.

**Mac:** the Metal driver for Apple silicon is included, but nobody has run this demo on a Mac yet. [MAC_TESTING.md](MAC_TESTING.md) lists what is left to test.

`PORT` changes the port. The server listens on localhost only.

### Start faster with Leyden

```bash
./run.sh
```

The first run builds the demo and records an [AOT cache](https://openjdk.org/jeps/514). Later runs start from that cache. It needs JDK 25 on the `PATH` or in `JAVA_HOME`. `./run.sh --plain` starts without the cache.

| Median of 5 starts, RTX 4090, JDK 25.0.2 | Without | With |
|---|---:|---:|
| The page answers | 0.56 s | 0.23 s |
| The network and the wind are on the GPU | 3.66 s | 2.80 s |

The kernels are still compiled for the GPU at each start; the cache does not cover them.

## Try

1. **Press Less drag** and watch the van. The dashed line is where it began. The blue curve is what the network expects, and the orange dots are measured in the real air.
2. **Draw the worst shape** you can think of. A cup, open to the wind, is a good start. Then press it again.
3. **Press Keep this part**, paint over the cabin, and see what the wind makes of the rest.
4. **Compare Network and Real air.** The network knows only the average, so its wake is calm. The real one swings.
5. **Write your name** in the wind.
6. **Show the code.**

## How it works

```
drawing ─> distance to its edge ─> network (jitNN) ─> speed and pressure everywhere, drag ─> back through the network ─> a slightly better drawing, 72 times
                                                                                                                      └─> real air (TornadoVM) ─> drag, measured
```

1. **The real air** is [`Air`](src/main/java/demo/wind/Air.java), a kernel that moves nine kinds of particles through 384 x 192 cells, thousands of times (the lattice Boltzmann method). It is right, and it takes a while.
2. **The network** in [`Guess`](src/main/java/demo/wind/Guess.java) is a Fourier neural operator. It looks at the shape as a sum of waves, so that a change at the nose reaches the tail in one step. It answers in about 20 ms.
3. **It learned** from 12,000 random shapes, which [`Examples`](src/main/java/demo/wind/Examples.java) blew on, in 14 minutes on an RTX 4090.
4. **Less drag** asks the network a question that the wind tunnel cannot answer: which way must each point of the edge move? [`Sculptor`](src/main/java/demo/wind/Sculptor.java) follows that slope, keeps the size, and stays near where you drew.
5. **The network can be fooled**, above all by an optimiser that looks for its mistakes. So the page never trusts it: the number that says **measured** is from the real air.

## How good is it?

- On 512 shapes that it has never seen, the network's drag is off by 3.1% in the median, and by less than 10.6% for nine of ten. Its picture of the air is worse: it is off by 42% of what the shape changes, mostly in the wake.
- Eight shapes, among them a box, a disc, a wall and random ones, lost 63% to 95% of their drag, measured in the real air. For the final shapes, the network and the real air differed by 0.06 at most.

**It is a flat world.** The air moves in two dimensions, in a tunnel with walls, and slowly for its thickness: the Reynolds number is about a thousand at most, where a car has millions. The winners here are not cars. Drag is the push of the wind divided by the size of the shape.

## Train it yourself

[`Examples`](src/main/java/demo/wind/Examples.java) makes the shapes and [`Training`](src/main/java/demo/wind/Training.java) trains the network. Neither is needed to run the demo.

## Tests

`./mvnw package` runs them, on the GPU. They compare the drag of a disc with the books, the network on the GPU with plain Java, and check in the real air that **Less drag** tells the truth.

## License

[Apache License 2.0](LICENSE), the network included.

See also [Dream Arcade](https://github.com/mikepapadim/dream-arcade): a network that learned the rules of a game by watching it.
