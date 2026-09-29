# HNSW from scratch

An approximate nearest neighbour index - the kind of structure underneath
vector databases like Pinecone - built in plain Java 17 with no dependencies,
and measured against exact search on SIFT1M.

I'd used Pinecone in two projects without knowing what it does inside. This
project builds the index from the algorithm up: brute force first, then a flat
navigable small world graph, then the full hierarchical version, with every
step measured against the one before.

![SIFT1M recall vs throughput](results/sift1m-tradeoff.svg)

| on SIFT1M (1M × 128-d), one thread, Apple M2 | recall@10 | queries/s | distances computed per query |
|---|---:|---:|---:|
| brute force (exact) | 1.000 | 17.7 | 1,000,000 |
| HNSW, efSearch = 64 | 0.949 | 3,563 | 1,179 (0.12% of the data) |
| HNSW, efSearch = 192 | 0.990 | 1,434 | 2,823 |

So about **200× faster than brute force at 95% recall, and 80× at 99%**.

The more interesting results are about *why*, in [what I found](#what-i-found):
on SIFT the hierarchy - the "H" - contributes about 5%; the neighbour-selection
rule does the real work. The hierarchy only earns its keep when the data is
clustered.

---

## How it works

### The problem

Given a query vector, find the k stored vectors closest to it. The exact answer
means computing the distance to every stored vector: for SIFT1M that's a million
128-dimensional distances per query, about 55 ms. Everything below is about
computing far fewer distances and accepting that occasionally one of the true
top 10 is missed. *Recall@10* measures how often: the fraction of the true 10
nearest neighbours that the index actually returned.

### Idea 1: a graph you can walk downhill

Store each vector as a node and link it to some of its near neighbours. To
search, start at some node and repeatedly move to whichever neighbour is closer
to the query. Stop when no neighbour is closer. If the graph is well built, that
walk reaches the query's neighbourhood after visiting a tiny fraction of the
nodes.

The catch is the stopping point. "No neighbour is closer than me" is a *local*
minimum, not necessarily the true nearest node. On SIFT, pure greedy walking
stopped at the wrong node for 50-81% of queries, depending on how the graph was
built ([`GreedyFailures`](src/main/java/hnsw/tools/GreedyFailures.java) checks
every one of those stopping points really is a local minimum).

### Idea 2: search with a wider beam

Instead of tracking one current node, keep the best `ef` nodes seen so far and
keep expanding the closest unexplored one. The search is allowed to step
through a neighbour that's slightly worse than the best so far, which is how it
gets out of shallow local minima. It stops when the closest unexplored node is
already farther than the worst of the `ef` results.

That stopping rule is the only approximation in the whole algorithm, and it's a
bet, not a proof: a far node can have a near neighbour. `efSearch` is how
cautious the bet is. It's the dial that trades speed for recall, and each point
on the curve above is one setting of it.

### Idea 3: build the graph with the search itself

Insert vectors one at a time. For each new vector, search the graph built so far
for its nearest nodes, then link it to some of them in both directions.

Where do the long-distance links come from, the ones that let a search cross
the dataset in a few hops? Nobody adds them on purpose. The first vectors are
inserted into a nearly empty graph, so their "nearest" neighbours are far away.
Those early links become the highways. This only works because the insertion
order is random with respect to where the vectors are.

### Idea 4: choose neighbours for direction, not just distance

Each node can only keep a limited number of links, so something has to decide
which ones. The obvious rule is "keep the M nearest". The trouble is that the M
nearest often all sit in the same direction - the same cluster - so every link
leads somewhere the others already lead, and nothing leads out.

The rule HNSW uses: go through the candidates nearest first, and keep one only
if it's closer to the node than to every neighbour already kept. If an
already-kept neighbour is closer to the candidate than I am, I can reach the
candidate through that neighbour, so a direct link adds nothing. What survives
is roughly one link per direction.

A worked example (it's also a test,
[`heuristicWorkedExample`](src/test/java/hnsw/index/IndexTests.java)): the node
is at the origin, and the candidates, nearest first, are

| candidate | position | distance² from origin |
|---|---|---:|
| a | (1.0, 0.0) | 1.00 |
| b | (1.1, 0.1) | 1.22 |
| c | (0.0, 1.5) | 2.25 |
| d | (-2.0, 0.0) | 4.00 |

"Nearest 3" keeps a, b, c - two links pointing the same way. The rule keeps a,
drops b (b is 0.02 from a but 1.22 from the origin), keeps c, and keeps d even
though d is the farthest candidate, because it's the only one pointing left.
This is the pruning rule of a *relative neighbourhood graph*, a classic
structure that's always connected - which is the intuition for why it stops
graphs from splitting into islands.

### Idea 5: layers, like a skip list

A skip list is a sorted linked list with sparser "express" copies stacked on
top. You run along the top level until the next step would overshoot, drop a
level, and repeat.

HNSW does the same with graphs. Every vector lives on layer 0. Each vector is
also given a random top layer, where the chance of reaching layer *l* shrinks by
a factor of M per layer. So with M = 16, layer 1 holds about 1 in 16 of the
vectors, layer 2 about 1 in 256, and so on. On SIFT1M that's 1,000,000 → 62,846
→ 4,051 → 266 → 18. A search starts at the top, walks greedily across the sparse
upper layers (where each hop covers a long distance), drops down, and runs the
full `ef` search only on layer 0.

What that's supposed to buy: long-range links by construction, instead of by
luck of insertion order. What it actually buys, measured, is below.

### The three parameters

| parameter | what it controls | cost |
|---|---|---|
| `M` | links chosen per node per layer (capped at M on upper layers, 2M on layer 0) | memory, and work per search step |
| `efConstruction` | search width while inserting - how good a candidate list the neighbour rule chooses from | build time only |
| `efSearch` | search width while querying - the speed/recall dial | query time only |

---

## What I found

Distance computations per query are the main measure throughout. They're exact
and machine-independent - the same seeds give identical graphs and identical
counts on every run. Queries per second depend on the machine, and on this
laptop they only reproduced to within roughly 5-15% between runs.

### 1. On SIFT, the neighbour rule matters and the hierarchy barely does

Four variants from the same code, changing one thing at a time. Recall@10 and
distances per query at efSearch = 80:

| | SIFT, 100k vectors | clustered synthetic, 100k |
|---|---|---|
| flat, keep nearest M | 0.979 / 1,189 | 0.983 / 985 |
| flat, direction rule | 0.992 / 1,180 | 0.995 / 965 |
| layered, keep nearest M | **0.930** / 1,150 | **0.938** / 780 |
| layered, direction rule (HNSW) | 0.992 / 1,115 | **0.9997** / 752 |

With the "keep nearest" rule, adding layers makes things *worse*: recall stalls
around 0.95 even with a very wide search. With the direction rule the layers
help a little on SIFT and a lot on the synthetic data.

### 2. It's the clusters, not the dimension

My prediction was that the hierarchy would matter less as the data's intrinsic
dimension rose. That prediction was wrong: on clustered synthetic data the
hierarchy helped 1.3-2.4× at every intrinsic dimension from 16 to 128.

So I tested the other difference between SIFT and my synthetic data: the
synthetic data has 64 well-separated clusters. Same generator, same dimension,
only the number of clusters changed. Distances needed for recall@10 = 0.95:

| data | HNSW | flat, direction rule | hierarchy's gain |
|---|---:|---:|---:|
| intrinsic dim 16, **1 cluster** | 801 | 794 | none |
| intrinsic dim 16, **64 clusters** | 303 | 721 | 2.4× |
| intrinsic dim 128, **1 cluster** | 8,473 | 8,444 | none |
| intrinsic dim 128, **64 clusters** | 653 | 1,257 | 1.9× |

The upper layers pay off by jumping between clusters. Without clusters there is
nothing to jump between, and a flat graph is just as good. This matches
Munyampirwa, Lakshman and Coleman's finding that flat graphs match HNSW on
high-dimensional benchmarks.

Intrinsic dimension drives something else: total cost. Without clusters, going
from 16 to 128 intrinsic dimensions made every index about 10× more expensive,
and at 128 (statistically, random vectors) no index reached 99% recall even with
efSearch = 1024.

![cost of 95% recall as intrinsic dimension rises](results/dims-0.95.svg)

### 3. Cost grows faster than log n

HNSW is usually described as logarithmic. Over the range I could measure:

| vectors | HNSW | flat, direction rule | flat, uncapped (stage 2) |
|---:|---:|---:|---:|
| 100,000 | 627 | 726 | 1,026 |
| 300,000 | 827 | 883 | 1,464 |
| 1,000,000 | 1,200 | 1,244 | 2,117 |

(distances per query for recall@10 = 0.95)

Ten times the data cost about 1.9× more for HNSW. A log n search would be about
1.2×. Three sizes can't pin down the exponent, but it isn't log n at this scale:
with more vectors packed into the same space, the true top 10 have more close
competitors, and the search has to widen to keep the same recall. The
hierarchy's lead also shrank with n on SIFT: HNSW needed 14% fewer distances
than the flat graph with the same neighbour rule at 100k, and 4% fewer at 1M.

![cost of 95% recall as the dataset grows](results/sift-scaling-0.95.svg)

### 4. Build time and memory (SIFT1M)

| | build | graph memory | per vector |
|---|---:|---:|---:|
| HNSW | 345 s | 198 MB | 198 bytes |
| flat, direction rule | 407 s | 192 MB | 192 bytes |
| flat, uncapped (stage 2) | 498-634 s | 214 MB | 214 bytes |

The vectors themselves are 512 bytes each, so the graph adds about 40%. The
upper layers cost 6 MB. The uncapped flat graph builds slowest because its first
node becomes a hub with 800+ links, and every insert's search starts there.
Memory is an estimate from array sizes, checked against measured heap growth
(within 3-9%; the difference is JVM object padding).

### 5. Parameters (SIFT, 100k)

- **M:** 4 is too few - it never reaches 99% recall. From 8 to 48, search cost
  barely moves (588-653 distances for 95% recall) while memory grows from 136 to
  453 bytes per vector. More links per node means fewer hops but more distances
  per hop, and the two cancel.
- **efConstruction:** going from 50 to 400 cuts the cost of 99% recall by 18%
  and makes the build 6.4× slower. It buys quality at the high-recall end only.

Full tables are in [`results/`](results/).

### 6. Smaller things I checked

- **Ties.** SIFT's coordinates are integers, so exact distance ties are common
  (2% of top-100 positions). Scoring recall with ties accepted changed recall@10
  by less than 0.001, so it doesn't matter at k = 10.
- **Unrolled distance loop.** Summing into four independent accumulators instead
  of one made brute force 1.4× faster, not the 4× the dependency-chain argument
  suggests. Each query also streams far more memory than the CPU cache holds.

---

## Correctness

Recall is only as good as the ground truth it's scored against, so brute force
came first and was checked against someone else's answers. SIFT1M ships with
published exact nearest neighbours. Over all 10,000 queries × top 100:

| | positions |
|---|---:|
| identical ids | 980,481 |
| different ids at exactly equal distance (ties, both correct) | 19,519 |
| real mismatches | **0** |

A naive id-by-id comparison would have reported 2% errors in a correct
implementation. For SIFT the distance comparison is exact: every squared
distance is an integer below 2²⁴, where 32-bit floats still represent integers
exactly.

The test suite ([`Tests.java`](src/test/java/hnsw/Tests.java),
[`IndexTests.java`](src/test/java/hnsw/index/IndexTests.java)) covers the heaps,
file format, ground truth, graph invariants, the local-minimum property, the
neighbour rule's worked example, level distribution, determinism, and that the
stripped-down HNSW builds the stage 2 graph link for link. I checked the tests
can fail by planting bugs and confirming they catch them.

---

## Architecture

```
src/main/java/hnsw/
  distance/  DistanceFunction, SquaredL2, CosineDistance
  data/      VectorIO (.fvecs/.ivecs), Dataset, SyntheticClusters
  index/     KnnIndex, BruteForceIndex, FlatNswIndex, HnswIndex,
             TopK (bounded max-heap), CandidateQueue (min-heap), VisitedSet
  bench/     GroundTruth, Benchmark
  tools/     Bench, Plot, Generate, Stats, VerifyGroundTruth, GreedyFailures
```

Decisions worth knowing about:

- **Squared distance, no square root.** The index only ever compares distances,
  and the square root never changes which of two is smaller.
- **Ties broken by id** in the top-k heap, so ground truth is a single fixed
  answer regardless of scan order or how the work is split across threads.
- **Two heaps per search:** a min-heap of nodes still to explore (closest first)
  and a max-heap of the best `ef` found (worst on top, so "is this better than my
  worst?" is O(1)).
- **Visited set by search number.** Each slot stores which search last touched
  it, and starting a search just increments the number. Clearing a million
  entries per query would cost O(n), the very thing the graph avoids.
- **Ablation switches in one class.** A level multiplier of 0 gives a flat
  graph, and the neighbour rule is a flag, so the comparisons above change one
  thing at a time.
- **No libraries anywhere** - including the charts, which are SVG written by
  hand in [`Plot.java`](src/main/java/hnsw/tools/Plot.java).

---

## Running it

Needs Java 17 and about 4 GB of free memory for SIFT1M.

```bash
./scripts/fetch_sift.sh     # SIFT1M, ~530 MB, SHA-256 checked
./scripts/build.sh
./scripts/test.sh
./scripts/bench.sh stage4   # every result above, ~1.5 hours on an M2
./scripts/bench.sh plots    # redraw charts and tables from the CSVs
```

`./scripts/bench.sh` with no argument runs all four stages. Synthetic data is
generated from fixed seeds, so it needs no download. Each result file in
`results/` can be traced to the run and commit that produced it via
[`results/ENVIRONMENT.txt`](results/ENVIRONMENT.txt).

---

## Limitations

- **Insert-only.** No deletes or updates. Vectors are inserted once, in file
  order.
- **No persistence.** The index is rebuilt in memory on every run; SIFT1M takes
  about 6 minutes.
- **Single-threaded.** Build and search both run on one thread, and search is
  not thread-safe: each index reuses one visited set and one candidate queue.
- **Everything in heap memory,** stored as one Java array per vector.
- **Scalar distance code.** No SIMD.
- **L2 only on real data.** Cosine distance is implemented and unit-tested but
  hasn't been benchmarked on a real cosine dataset.
- **No guaranteed connectivity.** At 1M, 35 nodes can't be reached on layer 0
  from the entry point. That's measured from one fixed node, so it's a rough
  proxy, but nothing in the construction guarantees every vector is findable.
- **Measured on one laptop.** QPS reproduced within about 5-15%. In the headline
  run the flat baselines were measured while the machine was busy (their QPS
  ranges are wide in [the table](results/sift1m-tradeoff.md)), so the chart
  overstates HNSW's QPS lead. A clean side-by-side re-run gave HNSW +4-19% QPS
  over the flat graph with the same neighbour rule, consistent with its 4-9%
  fewer distances. Compare the indexes by distance counts.
- **Three dataset sizes** (100k-1M) - enough to rule out log n in this range,
  not to fit an exponent.

## What I'd do next

1. **Persistence:** store each layer's links in one flat array and memory-map
   the vectors, so a built index loads instantly. This also removes the
   per-vector object overhead.
2. **Concurrent search:** give each thread its own visited set and queue, then
   measure how QPS scales across cores.
3. **Parallel build:** a lock per node's link list. The subtle part is
   publishing a new entry point safely.
4. **Deletes:** mark as deleted and skip in results first, then repair the
   neighbours of deleted nodes in the background.
5. **Test the hubs explanation directly:** measure how often each node is
   traversed in the flat graph, on SIFT versus the clustered data.
6. **SIMD distances** with Java's Vector API, and a cosine benchmark on GloVe.

## References

- Y. Malkov, A. Ponomarenko, A. Logvinov, V. Krylov. *Approximate nearest
  neighbor algorithm based on navigable small world graphs.* Information
  Systems, 2014.
- Y. Malkov, D. Yashunin. *Efficient and robust approximate nearest neighbor
  search using Hierarchical Navigable Small World graphs.*
  [arXiv:1603.09320](https://arxiv.org/abs/1603.09320).
- G. Toussaint. *The relative neighbourhood graph of a finite planar set.*
  Pattern Recognition, 1980.
- B. Munyampirwa, V. Lakshman, B. Coleman. *Down with the Hierarchy: The 'H' in
  HNSW Stands for "Hubs".* [arXiv:2412.01940](https://arxiv.org/abs/2412.01940).
- H. Jégou, M. Douze, C. Schmid. *Product quantization for nearest neighbor
  search.* IEEE TPAMI, 2011 - the source of SIFT1M.
