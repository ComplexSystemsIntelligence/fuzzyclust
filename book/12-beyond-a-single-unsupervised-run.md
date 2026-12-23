# 12 Beyond a single unsupervised run: partial supervision, co-clustering, collaboration, and ensembles

> All algorithms so far take one data matrix, cluster its rows without outside knowledge, and return the partition of one run. This chapter relaxes each of these restrictions.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/book/12-beyond-a-single-unsupervised-run.html

## Chapter 12
Beyond a single unsupervised run: partial supervision, co-clustering, collaboration, and ensembles

All algorithms so far take one data matrix, cluster its rows without outside knowledge, and return the partition of one run. This chapter relaxes each of these restrictions. Partial supervision lets a few class labels (Pedrycz and Waletzky) or a few must-link and cannot-link pairs (Grira, Crucianu, and Boujemaa) steer the partition toward the structure the user means; co-clustering (FCCM of Oh, Honda, and Ichihashi; Fuzzy CoDoK of Kummamuru, Dhawale, and Krishnapuram) clusters the rows and the columns of an object–item matrix at once; collaborative clustering (Pedrycz) reconciles the partitions of several data sites that describe the same objects without exchanging their data; and cluster ensembles (Strehl and Ghosh, Punera and Ghosh, and Fred and Jain) combine a library of runs into a consensus that is typically more accurate than its members and more reproducible than a single run, and they read the number of clusters off the agreement of the runs. Partial supervision and collaboration add a term to the c-means functional of chapter [3](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#partitioning-algorithms), co-clustering replaces it by an aggregation criterion, and ensembles combine its results; the methods live in fuzzyclust.semisupervised, .coclustering, .collaborative, and .ensemble.

### 12.1 Problem and idea

Fuzzy c-means finds the partition that the distance and the prototype shape make optimal, and that partition is not always the one the user wants. Two long parallel bars of points are a simple example (fig. [12.1]): with two spherical prototypes the c-means functional prefers a split across the bars, because the variance along the bars dominates the gap between them, whereas the user knows that the bars are the classes. Pedrycz and Waletzky [[165]] observed that the user often knows the class of a few samples, and added to the functional a term that penalizes the difference between the memberships of these labeled samples and their labels. Since the labeled and the unlabeled samples share the prototypes, a handful of labels moves the prototypes and rotates the whole partition. Labels presuppose an agreed list of classes; a weaker and often cheaper kind of knowledge says only that two samples belong together (must-link) or not (cannot-link): two images show the same scene, two records describe the same customer. Grira, Crucianu, and Boujemaa [[166]] penalize the expected number of violated pairs and combine the penalty with the competitive agglomeration of Frigui and Krishnapuram [[167]], which lets an overestimated number of clusters shrink to the number the data and the constraints support.

![Figure 12.1](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web86x.svg)

Figure 12.1. Two kinds of partial supervision on two parallel bars that FCM splits across. (a) Labels: a few samples carry a class label, and the supervision term pulls their memberships, and with them the shared prototypes, toward the classes. (b) Pairs: must-link and cannot-link constraints say only whether two samples belong together; their expected violation is penalized.

A second limitation is the data matrix itself. For a document–term matrix, a user–product table, or any other non-negative co-occurrence matrix, the rows and the columns are both entities worth clustering, and a cluster is a pair: a group of documents and the vocabulary that makes them a group (fig. [12.2]). Clustering the rows with a distance between sparse count vectors misses this duality. Oh, Honda, and Ichihashi [[168]] give each co-cluster two membership vectors, one over the objects and one over the items, and maximize the aggregation of the matrix entries that both memberships select; Kummamuru, Dhawale, and Krishnapuram [[169]] solve the same problem with a different regularizer that scales to large document collections.

![Figure 12.2](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web87x.svg)

Figure 12.2. Co-clustering of an object–item matrix (rows and columns reordered). Every co-cluster has a membership vector over the objects (stacked bars, left) and one over the items (bars on top, colored by the co-cluster of largest membership); the dense blocks on the diagonal are the co-occurrences that both memberships select.

The third limitation is organizational. The same objects—patients, customers, production batches—are often described at several data sites by different features, and the raw data cannot be pooled for reasons of confidentiality, size, or ownership. Pedrycz’s collaborative clustering [[170]] runs fuzzy c-means at every site and lets the sites exchange only their partition matrices (fig. [12.3]): each site re-clusters its own data with an additional term that pulls its memberships toward those of the other sites, weighted by a collaboration matrix. The structures are reconciled without moving any data, and how far each site has to move tells how much it disagrees with the rest.

![Figure 12.3](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web88x.svg)

Figure 12.3. Collaborative clustering of three data sites. Every site clusters its own features of the sameNobjects; the sites exchange only their partition matrices, and the collaboration weight α[ii,jj]says how strongly site iiis pulled toward the partition of site jj.

The last limitation is the single run. An alternating-optimization clusterer finds a local optimum that depends on its start, and the partition depends on the sample and on the features it saw; restarts (`n_init`) keep the run with the lowest objective but discard the information in the others. A cluster ensemble [[171]] keeps all of them (fig. [12.4]). A library of partitions is generated by random starts, sub-samples, feature subsets, or different numbers of clusters. It is summarized by the co-association matrix, the average similarity of the membership vectors of two objects, which needs no matching of cluster labels between the members, and a consensus function partitions the objects from this matrix. Punera and Ghosh [[172]] showed how to use the soft partitions directly instead of hardening them first. Fred and Jain [[173]] used the co-association matrix to choose the number of clusters: when the members over-segment the data, the natural groups form the partition of its dendrogram that survives the widest range of thresholds.

![Figure 12.4](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web89x.svg)

Figure 12.4. From a library of soft partitions to a consensus. The members may have different numbers of clusters; the co-association matrix compares only co-memberships, so their cluster labels need not be matched, and the consensus function partitions the objects from it.

### 12.2 Theory

The notation is that of the book: 𝐗∈ℝN×n with rows 𝐱k, memberships μik in 𝐔∈ℝc×N (stored transposed in the code), prototypes 𝐯i, squared Euclidean distances Dik2=‖𝐱k−𝐯i‖2, index i or j for clusters and k or l for samples. The starting point is fuzzy c-means with m=2: the functional J=∑i∑kμik2Dik2 ([3.3](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#x5-38003r3)), its membership formula μik=1∕∑j(Dik2∕Djk2) ([3.6](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#x5-38006r6)), and its prototype update ([3.7](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#x5-38007r7)). The supervised and the collaborative algorithms add a quadratic term to J and keep m=2, the value for which their papers derive closed-form updates. We treat partial supervision by labels (section [12.2.1]) and by pairs (section [12.2.2]), co-clustering (section [12.2.3]), collaboration (section [12.2.4]), and ensembles (sections [12.2.5] and [12.2.6]).

#### 12.2.1 Fuzzy c-means with partial supervision

Let bk∈{0,1} indicate whether sample k is labeled and let fik≥0, ∑ifik=1, be its label—the indicator of its class or, more generally, a fuzzy label vector; class j is tied to cluster j, and surplus clusters are unsupervised. Pedrycz and Waletzky [[165]] minimize

| J=∑i=1c∑k=1Nμik2Dik2+α∑i=1c∑k=1N(μik−fikbk)2Dik2 | (12.1) |
|---|---|

under ∑iμik=1. The second term measures, in the metric of the clustering, how far the memberships of the labeled samples are from their labels; for an unlabeled sample it reads αμik2Dik2 and merely rescales the c-means term. Setting the derivative of the Lagrangian to zero gives

| μik=11+α[1+α(1−bk∑j=1cfjk)∑j=1cDik2∕Djk2+αfikbk], | (12.2) |
|---|---|

which is the FCM membership for an unlabeled sample and, for a labeled one, the convex combination 11+αμikFCM+α1+αfik: the label is followed to the degree α∕(1+α). The prototypes are weighted means with the weights of both terms,

| 𝐯i=∑k=1Nwik𝐱k∑k=1Nwik,wik=μik2+α(μik−fikbk)2. | (12.3) |
|---|---|

The influence of the labels on the prototypes is not monotone in α. For a labeled sample whose membership has reached its label, the supervision weight α(μik−fik)2 vanishes, while every unlabeled sample carries the weight (1+α)μik2; a very large α therefore clamps the labeled memberships but lets the unlabeled majority outweigh them in ([12.3]). The paper recommends α proportional to N∕Nb, the ratio of all samples to the Nb=∑kbk labeled ones, so that the labeled minority is not ignored; the examples show that moderate values, α≈1, move the partition most. Because class j is tied to cluster j, a random start that places cluster j next to the samples of another class makes the supervision fight the geometry; starting every supervised prototype at the mean of its labeled samples avoids this. New samples carry no label and receive FCM memberships to the supervised prototypes.

![Algorithm\special {t4ht^+}](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web90x.svg)

In a nutshell: Fuzzy c-means with partial supervision

- Adds to the c-means functional the distance-weighted squared difference between the memberships of the labeled samples and their labels; the labels act on the whole partition through the shared prototypes.
- Labeled memberships are convex combinations of the FCM membership and the label, with weight α∕(1+α) on the label; unlabeled samples keep the FCM formula.
- Parameters: the weight α (moderate values move the partition most; N∕Nb is the paper’s rule), the number of clusters (at least the number of classes), and the start (at the labeled means).
- Use when a few samples of every class are known and the unsupervised optimum differs from the classes; m=2.

#### 12.2.2 Pairwise constraints and competitive agglomeration

Let M be the set of must-link and 𝒞 the set of cannot-link pairs (k,l). Under memberships μik, the degree to which a must-link pair is separated is ∑i∑j≠iμikμjl and the degree to which a cannot-link pair is together is ∑iμikμil; summed over all pairs, these degrees give the expected number of violated constraints when every sample is assigned at random according to its memberships. Grira, Crucianu, and Boujemaa [[166]] minimize, with the fuzzy cardinalities Ni=∑kμik,

| J=∑i=1c∑k=1Nμik2Dik2+α[∑(k,l)∈M∑i=1c∑j≠iμikμjl+∑(k,l)∈𝒞∑i=1cμikμil]−β∑i=1cNi2. | (12.4) |
|---|---|

The last term is the competitive agglomeration bias of Frigui and Krishnapuram [[167]]: it rewards large clusters, so the clusters compete for samples and those that lose them can be discarded. Let Cik=∑l:(k,l)∈M(1−μil)+∑l:(k,l)∈𝒞μil be the cost of placing sample k in cluster i: the expected number of constraints it would violate there, given the current memberships of its partners. The Lagrange conditions, solved with the cross terms held at their previous values, give the FCM membership plus two corrections,

| μik=1∕Dik2∑j1∕Djk2+α2Dik2(C¯k−Cik)+βDik2(Ni−N¯k), | (12.5) |
|---|---|

where C¯k and N¯k are the means of Cjk and Nj over the clusters, weighted by 1∕Djk2. A cluster in which k violates fewer constraints than on average gains membership, and with β>0 a cluster larger than average gains membership. The corrections are weighted by 1∕Dik2 and cancel for a sample that is much closer to one prototype than to the others, so the constraints act most strongly on the ambiguous samples near the cluster boundaries. Negative values are clipped and the memberships renormalized, as in competitive agglomeration. The penalty α is in the units of the squared distances. Grira et al. renew it at every iteration so that the constraint term is commensurate with the data term: the mean membership-weighted squared distance, scaled by the ratio of samples to constraints,

| α=N\|M\|+\|𝒞\|∑i,kμik2Dik2∑i,kμik2. |
|---|

The automatic rule of fuzzyclust omits the normalization by ∑i,kμik2 and uses α=∑i,kμik2Dik2∕(|M|+|𝒞|), the published value times ∑i,kμik2∕N∈[1∕c,1]; the two agree for a crisp partition. The agglomeration weight follows the schedule of competitive agglomeration,

| β(l)=η0e−l∕τ∑i,kμik2Dik2∑iNi2, | (12.6) |
|---|---|

strong at the start and decaying with the iteration l, and clusters whose cardinality Ni falls below a minimum are removed. The prototypes are the FCM means ([3.7](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#x5-38007r7)).

![Algorithm\special {t4ht^+}](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web91x.svg)

In a nutshell: Pairwise-constrained competitive agglomeration

- Penalizes the expected number of violated must-link and cannot-link pairs; the membership update shifts membership toward the clusters in which a sample violates fewer constraints.
- Pairs need no list of classes and are cheap to collect; fewer pairs need a larger penalty, and a few pairs may be satisfied by bending the boundary locally.
- Optional competitive agglomeration: start with too many clusters, let them compete, and discard the small ones; the usable window of η0 lies between “no competition” and “one cluster takes all”.
- Parameters: α (or the automatic rule), η0, τ, minimal cardinality; m=2.

#### 12.2.3 Fuzzy co-clustering of objects and items

Let 𝐑=[rkj]∈ℝ≥0N×M be an object–item matrix (counts, frequencies, TF-IDF weights). A co-cluster i has object memberships uik and item memberships wij, with the constraints ∑iuik=1 for every object (an object is shared among the co-clusters, as in FCM) and ∑jwij=1 for every co-cluster (each co-cluster distributes one unit of membership over the items). The quantity to be maximized is the aggregation degree

| ∑i=1c∑k=1N∑j=1Muikwijrkj=∑i,kuikaik=∑i,jwijbij,aik=∑jwijrkj,bij=∑kuikrkj, | (12.7) |
|---|---|

large when the objects of a co-cluster cooccur with its items. The aggregation aik is a weighted mean of the row of object k over the items of co-cluster i, and bij is a weighted sum of the column of item j over the objects of the co-cluster. The aggregation degree alone is linear in each membership set and is maximized by crisp, degenerate memberships, with the whole item membership of a co-cluster on its single most frequent item. Oh, Honda, and Ichihashi [[168]] regularize both sets by their entropies, the device of Miyamoto and Mukaidono for fuzzy c-means [[23]], and maximize

| JFCCM=∑i,k,juikwijrkj−λu∑i,kuiklog⁡uik−λw∑i,jwijlog⁡wij. | (12.8) |
|---|---|

The necessary conditions are soft-max assignments,

| uik=exp⁡(aik∕λu)∑l=1cexp⁡(alk∕λu),wij=exp⁡(bij∕λw)∑l=1Mexp⁡(bil∕λw), | (12.9) |
|---|---|

alternated until the object memberships settle. The weights are measured in the units of the aggregations they temper: λu like a typical entry of 𝐑, and λw like an entry summed over the objects of a co-cluster, so its scale grows with the size of the data. A small λ makes the corresponding memberships crisp; a large one drives them to the uniform values 1∕c and 1∕M. New objects receive memberships by the first formula with the fitted item memberships.

![Algorithm\special {t4ht^+}](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web92x.svg)

In a nutshell: FCCM

- Clusters rows and columns of a non-negative co-occurrence matrix at once; a co-cluster is a group of objects with the items that characterize it.
- Maximizes the aggregation degree regularized by the entropies of both membership sets; the updates are soft-max assignments, and no distance between rows is needed.
- Parameters: λu (in the units of a row mean) and λw (in the units of a column sum over a co-cluster); outside a window of λw the solution degenerates.
- Use for document–term, user–item, or other count tables; restarts (`n_init`) keep the largest objective.

Kummamuru, Dhawale, and Krishnapuram [[169]] replace the entropies by quadratic regularizers,

| JCoDoK=∑i,k,juikwijrkj−Tu∑i,kuik2−Tw∑i,jwij2. | (12.10) |
|---|---|

The necessary conditions are then linear: a membership is the uniform value plus a multiple of the deviation of its aggregation from the mean aggregation,

| uik=1c+12Tu(aik−1c∑l=1calk),wij=1M+12Tw(bij−1M∑l=1Mbil), | (12.11) |
|---|---|

followed by clipping at zero and renormalization. No exponentials are evaluated, which removes the overflow of ([12.9]) for large aggregations, and the clipping sets the item memberships of the irrelevant terms to exactly zero, which gives a sparse and readable result for document collections with large vocabularies.

![Algorithm\special {t4ht^+}](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web93x.svg)

In a nutshell: Fuzzy CoDoK

- The FCCM aggregation with quadratic instead of entropy regularizers: linear updates, clipping instead of exponentials.
- Sparse item memberships (irrelevant items get zero), no overflow for large aggregations, and a wider usable range of the item weight Tw.
- Parameters: Tu and Tw in the units of FCCM’s λu and λw.

#### 12.2.4 Collaborative fuzzy clustering

The same N objects are described at P sites by data 𝐗[ii]∈ℝN×nii, ii=1,…,P. All sites look for c clusters, with memberships μik[ii], prototypes 𝐯i[ii] in their own feature spaces, and squared distances Dik2[ii]. The collaboration matrix α[ii,jj]≥0 states how strongly site ii takes the partition of site jj into account. Pedrycz [[170]] lets site ii minimize

| Q[ii]=∑i,kμik2[ii]Dik2[ii]+∑jj≠iiα[ii,jj]∑i,k(μik[ii]−μik[jj])2Dik2[ii], | (12.12) |
|---|---|

in which the other sites enter only through their memberships. With α¯[ii]=∑jj≠iiα[ii,jj] and the communicated memberships

| φik[ii]=∑jj≠iiα[ii,jj]μik[jj]1+α¯[ii], | (12.13) |
|---|---|

the Lagrange conditions give

μik[ii]=φik[ii]+1−∑l=1cφlk[ii]∑l=1cDik2[ii]∕Dlk2[ii],(12.14)𝐯i[ii]=∑kwik[ii]𝐱k[ii]∑kwik[ii],(12.15)wik[ii]=μik2[ii]+∑jj≠iiα[ii,jj](μik[ii]−μik[jj])2

Themembershipisaconvexcombinationoftheothersites’memberships,withtotalweightα¯∕(1+α¯),andofthesite’sownFCMmembership;theprototypeweightsaddtotheFCMweightthedisagreementwiththeothersites.Thealgorithmhastwophases.Inthefirst,everysiterunsFCMindependently,andtheclustersofthesitesarematchedbytheHungarianalgorithmonthemembershipoverlap𝐔[1]𝐔[jj]𝖳,becausethesitesmustrefertothesameclusters.Inthesecond,thesitesiteratesynchronously:eachupdatesitsprototypesandmembershipsby([12.14])and([12.15])fromthepartitionstheotherscommunicatedinthepreviousround,untilnomembershipchangesbymorethan𝜖.AsitewhoserowofthecollaborationmatrixiszerokeepsminimizingitsplainFCMfunctionalinthesecondphase,soitstaysatitsphase-onesolutionuptothetoleranceofthefirstphase.Thecollaborationmatrixneednotbesymmetric:asitemaylistenwithoutbeinglistenedto.

Twoquantitiessummarizetheresult.Thedistancebetweenthepartitionsoftwosites,1N∑i,k(μik[ii]−μik[jj])2,ortheirfuzzyRandindex([4.19](https://complexsystemsintelligence.github.io/fuzzyclust/book/04-cluster-validity-and-the-number.html#x6-78004r19)),measureshowwellthesitesagree;themeanabsolutechangeofasite’smembershipsfromthefirsttothesecondphasemeasureshowmuchthesitehadtogivein,andthereforehowmuchitsviewoftheobjectsdifferedfromtheothers’.

![Algorithm\special {t4ht^+}](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web94x.svg)

Inanutshell:Collaborativefuzzyclustering

- Thesameobjectsaredescribedatseveralsitesbydifferentfeatures;thesitesexchangeonlypartitionmatrices,neverdata.
- EachsiteminimizesitsFCMfunctionalplusthedistance-weighteddisagreementwiththeothersites’memberships;membershipsbecomeconvexcombinationsofownandcommunicatedmemberships.
- Thecollaborationmatrixsetshowmuchsiteiitrustssitejjandmaybeasymmetric;alargerweightpullsthepartitionstogethermonotonically.
- Themembershipchangeofasitefromtheindependenttothecollaborativephaselocatesthesitesthatdisagree;m=2.

#### 12.2.5Clusterensemblesandconsensusfunctions

ConsideralibraryofQsoftpartitions𝐔(1),…,𝐔(Q)ofthesameNobjects;memberqhascqclustersandmembershipvectors𝛍k(q)∈ℝcq.Infuzzyclusttheensemblegeneratesthelibraryitself:everymemberisthebaseclusterer(fuzzyc-meansbydefault),fittedwithitsownrandomstartonarandomshareofthesamplesandofthefeaturesandwithanumberofclustersdrawnfromagivenset,andthemembershipsofallsamplescomefromitspredict_proba.StrehlandGhosh[[171]]callthetaskofcombiningsuchpartitionswithoutaccesstothedataknowledgereuse;themembers’clusterlabelsarearbitrary,soaconsensusfunctionmustbeinvarianttothem.

Theco-associationmatrix.Comparingobjectsratherthanclustersmakesthelabelsirrelevant.Thesoftco-associationoftwoobjectsisthelibraryaverageofthesimilarityoftheirmembershipvectors,

| skl=1Q∑q=1Q⟨𝛍k(q),𝛍l(q)⟩‖𝛍k(q)‖‖𝛍l(q)‖orskl=1Q∑q=1Q∑i=1cqμik(q)μil(q). | (12.16) |
|---|---|

Forcrispmembersbothequalthefractionofmembersthatputkandlintothesamecluster,whichistheevidenceaccumulationmatrixofFredandJain[[173]]andthesimilarityoftheCSPAalgorithmofStrehlandGhosh.Forsoftmemberstheinnerproduct(right)istheprobabilitythattwoindependentdrawsfromthemembershipvectorslandinthesamecluster;itisbelowoneevenfork=l,andthemoresothefuzzierthemember.Thecosine(left,thedefault)normalizesthemembershipvectorsofeverymember,sothatanobjectisfullyco-associatedwithitselfandwitheveryobjectthathasthesamemembershipvector;thescaleof𝐒=[skl]thendoesnotdependonthefuzzinessorthenumberofclustersofthemembers.Thematrix𝐒issymmetricwithentriesin[0,1].

Consensusfunctions.Fivewaystoobtaincconsensusclustersareimplemented.(i)FCMontherowsof𝐒:therow𝐬kistheprofileofobjectk’sco-associationswithallobjects,andobjectsofoneconsensusclusterhavesimilarprofiles;fuzzyc-meanswithm=2clusterstheseN-dimensionalrows.InsuchahighdimensionFCMfromarandompartitiondriftstothetrivialfixedpointofallprototypesatthegrandmean,sotheprototypesareseededwithk-means++.(ii)Spectralpartitioning[[174]]ofthegraphwithadjacency𝐒;ittakestheplaceoftheMETISpartitioner[[175]]usedinCSPAandinthesoftsCSPAofPuneraandGhosh[[172]].(iii)Hierarchicalclusteringofthedistance1−skl(evidenceaccumulation,section[12.2.6]).(iv)Thesoftmeta-clusteringalgorithmsMCLA[[172]]:everyclusterofeverymemberisahyperedge,itsmembershipvectorovertheNobjects;the∑qcqhyperedgesaregroupedintocmeta-clustersbythesimilarityofthesevectors(fuzzyclustusestheircosinesimilarityandspectralpartitioninginplaceofMETIS),everymeta-clusteriscollapsedintoitsmeanmembershipvector,andanobject’sconsensusmembershipisitscollapsedmembershipnormalizedoverthemeta-clusters.(v)Information-theoretick-meansITK[[172]]:theconcatenatedmembershipvectorsofanobject,dividedbyQ,formadistribution𝐩koverallclustersofthelibrary,andk-meanswiththeKullback–LeiblerdivergenceKL(𝐩k∥𝐦i)asdistortionpartitionsthesedistributions;itscentroids𝐦iarearithmeticmeans,andrestartskeepthesmallesttotaldivergence.Thehardconsensusfunctions(ii),(iii),and(v)receivesoftmembershipsinthespaceoftheco-associations:themeanrowofeveryconsensusclusterisitsprototype𝐳i=∑k∈i𝐬k∕|i|,andeveryobjectreceivestheFCMmembershipofitsrow,

| μik∗=1∑j=1c‖𝐬k−𝐳i‖2∕‖𝐬k−𝐳j‖2, | (12.17) |
|---|---|

thesameruleasfor(i),sothatallconsensusmembershipsareononescale.Anewobjectispassedthrougheverymember,itsco-associationswiththetrainingobjectsfollowfrom([12.16]),and([12.17])(orthemeta-clustersofsMCLA)givesitsconsensusmembership.TheclassicalhardconsensusfunctionsCSPAandMCLAofStrehlandGhoshare(ii)and(iv)appliedtocrispmembers.

![Algorithm\special {t4ht^+}](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web95x.svg)

Inanutshell:Fuzzyclusterensemble

- Combinesalibraryofsoftpartitions(randomstarts,sub-samples,featuresubsets,variousc)throughtheco-associationmatrix,whichneedsnomatchingofclusterlabels.
- Theconsensusistypicallybetterthantheaveragememberandfarmorereproduciblethanasinglerun;mostofthegaincomeswiththefirstfewmembers.
- Parameters:librarysize,sampleandfeaturefractions,memberclusternumbers,consensusfunction(FCMontherowsof𝐒,spectral,hierarchical,sMCLA,ITK),similarity(cosineorinnerproduct).
- CostsQfitsplusanN×Nmatrix;useforunstableclusterers,weakviewsofthedata,ortochoosec(nextsection).

#### 12.2.6Evidenceaccumulationandthelifetimecriterion

FredandJain[[173]]usetheco-associationmatrixofmembersthatdeliberatelyover-segmentthedata:k-meansrunswithmanymoreclustersthanexpectedandadifferentnumberforeachrun.Objectsofonenaturalgrouparesplitdifferentlybydifferentmembersbutstaytogetherinmostofthem;objectsofdifferentgroupsarerarelytogether.Thedistancedkl=1−sklisclusteredhierarchically(singleoraveragelink);leth1≤h2≤⋯≤hN−1bethemergeheightsofthedendrogramandhN=1thelargestpossibledistance.Cuttingthedendrogramatathresholdin[hN−k,hN−k+1)yieldsexactlykclusters,andthelengthofthisinterval,

| τk=hN−k+1−hN−k,k=1,2,…, | (12.18) |
|---|---|

isthelifetimeofthek-clusterpartition.Thechosennumberofclustersistheoneoflongestlifetime,thepartitionleastsensitivetothechoiceofthethreshold.Thecriterioninheritsthebehaviorofthelinkage.Averagelinkcopeswithsoftmembers;singlelinkmergestwogroupsassoonasonechainofobjectsconnectsthem,andsincetheco-associationsofsoftmembersbetweenneighboringgroupsnevervanish,theone-clusterpartitionthenliveslongest.Themembersmustalsoover-segment:amemberwithfewerclustersthangroupsmergessomegroups,andnoamountofevidenceseparateswhatnomemberseparates.

![Algorithm\special {t4ht^+}](https://complexsystemsintelligence.github.io/fuzzyclust/book/main_web96x.svg)

Inanutshell:Evidenceaccumulation

- Thechosennumberofclustersisthatofthepartitionoftheco-associationdendrogramthatpersistsoverthewidestrangeofthresholds.
- Needsover-segmentingmembers;beyondthat,theexactrangeofmemberclusternumbershardlymatters.
- Averagelinkworkswithsoftmembers;singlelinkcanbedefeatedbychainsofintermediateobjects.
- Parameters:rangeofmemberclusternumbers,linkage,largestkconsidered.

### 12.3Usingitinfuzzyclust

Thefoursub-packagesfollowtheconventionsofthetoolbox.ThesupervisedestimatorsderivefromBaseFuzzyClustererandtakethesupervisionasargumentsoffit;theco-clusteringestimatorsandtheensemblearescikit-learnclustererswithfit(X);thecollaborativeestimatortakesalistofdatasites.Allacceptpandasinputandhavearandom_state,andtheirpartitionscanbecomparedwiththefuzzyRandindicesoffuzzyclust.validity(section[4.2.8](https://complexsystemsintelligence.github.io/fuzzyclust/book/04-cluster-validity-and-the-number.html#comparing-fuzzy-partitions)).

fuzzyclust.semisupervised.SemiSupervisedFCM

n_clusters=3,alpha=1.0|"uto"/span>(N∕Nb),m=2.0(fixed),tol,max_iter,init="abels""andom""means++"array,n_init,random_state,verbose.
fit(X,y)withyalabelvector(-1=unlabeled)oralabel-membershipmatrix(N,c)whosezerorowsmarktheunlabeledsamples.Attributesmembership_,cluster_centers_,labels_,classes_,label_mapping_(classofeverycluster,-1forunsupervisedones),labelled_mask_,label_membership_,alpha_,covariances_;methodspredict_classes(X),score_labels(X,y).

fuzzyclust.semisupervised.PairwiseConstrainedFCM

n_clusters=3,alpha=1.0|"uto"/span>,agglomeration=0.0(η0),agglomeration_decay=10.0(τ),min_cardinality=1.0,m=2.0(fixed),tol,max_iter,init,n_init,random_state,verbose.
fit(X,must_link=pairs,cannot_link=pairs).Attributesn_clusters_,membership_,cluster_centers_,must_link_,cannot_link_,must_link_satisfied_,cannot_link_satisfied_,alpha_,cardinalities_.Utilitiesconstraint_satisfaction(labels,must_link,cannot_link),check_pairwise_constraints;generatorsmake_partially_labeled_pair,make_partial_labels,make_pairwise_constraints;plotsplot_label_propagation,plot_pairwise_constraints.

fuzzyclust.coclustering.FCCM,FCoDoK

n_clusters=3,lambda_u=1.0(λuorTu),lambda_w=1.0(λworTw),tol,max_iter,init="andom""means++"array,n_init(largestobjectivekept),random_state,verbose.
fit(R)withanon-negativematrix.Attributesmembership_(N,c),item_membership_(M,c),labels_,item_labels_,aggregation_,objective_,objective_history_;transformreturnstheaggregationsaik,predict_probatheobjectmembershipsofnewrows.Generatormake_block_matrix;plotsplot_coclusters(reorderedheatmap),plot_item_memberships.

fuzzyclust.collaborative.CollaborativeFCM

n_clusters=3,alpha=0.5(scalarorP×Pmatrix),m=2.0(fixed),tol,max_iter,init,n_init,random_state,verbose.
fit([X_1,...,X_P]).Attributes(listsoverthesites)memberships_,cluster_centers_,labels_,independent_memberships_,independent_centers_;arraysalpha_,objective_,objective_history_,partition_distances_,collaboration_change_,consensus_membership_.Methodspredict_proba,predict,transformonlistsofsites,site_agreement(index=fuzzy_rand_index).Utilityalign_partitions;generatormake_collaborative_sites;plotsplot_site_partitions,plot_collaboration_trajectory.

fuzzyclust.ensemble.FuzzyClusterEnsemble

n_clusters=3|None(lifetimecriterion),base_estimator=None(FCM;anyclustererwithpredict_proba),n_estimators=10,base_n_clusters=None|int|sequence,sample_fraction=1.0,feature_fraction=1.0,consensus="cm"pectral""ierarchical""mcla""tk"/span>,linkage="verage"ingle""omplete"/span>,similarity="osine""roduct"/span>,max_clusters=20,random_state,verbose.
Attributesbase_estimators_,base_memberships_,base_feature_subsets_,coassociation_,consensus_membership_(=membership_),labels_,n_clusters_,consensus_centers_,lifetimes_,linkage_,meta_cluster_labels_,base_agreement_.Functionscoassociation_matrix,evidence_accumulation,soft_mcla,information_theoretic_kmeans,cspa,mcla,stability_curve(X,n_estimators_grid,n_repeats,index);generatormake_overlapping_blobs;plotsplot_coassociation,plot_lifetimes.

Partiallabelsandpairwiseconstraintsarepassedtofit:

```
fcm =FCM(n_clusters=2,random_state=0).fit(X)
ssfcm =SemiSupervisedFCM(n_clusters=2,alpha=1.0,random_state=0).fit(X,y_partial)
print(f/span>FCM ARI={adjusted_rand_score(y,fcm.labels_):.2f},/span>      f/span>SSFCM ARI={adjusted_rand_score(y,ssfcm.labels_):.2f},/span>      f/span>accuracy oftheclassprediction={ssfcm.score_labels(X,y):.2f}/span>)

```

```
must_link, cannot_link=make_pairwise_constraints(y,n_must_link=50,n_cannot_link=50,random_state=0)
fcm =FCM(n_clusters=2,random_state=0).fit(X)
pcca =PairwiseConstrainedFCM(n_clusters=2,alpha=5.0,random_state=0)
pcca.fit(X, must_link=must_link,cannot_link=cannot_link)
print(f/span>FCM  ARI={adjusted_rand_score(y,fcm.labels_):.2f}/span>)
print(f/span>PCCA ARI={adjusted_rand_score(y,pcca.labels_):.2f},satisfiedmust-link/span>      f/span>{pcca.must_link_satisfied_:.2f}, cannot-link{pcca.cannot_link_satisfied_:.2f}/span>)

```

Aco-clusteringreturnsmembershipsfortherowsandforthecolumns:

```
fccm =FCCM(n_clusters=4,lambda_u=0.1,lambda_w=20.0,n_init=5,random_state=0).fit(R)
print(f/span>FCCM documentsARI={adjusted_rand_score(doc_topic,fccm.labels_):.2f},/span>      f/span>topical termsARI={adjusted_rand_score(term_topic[topical],fccm.item_labels_[topical]):.2f}/span>)

```

Thecollaborativeestimatortakesthesitesasalistandreportshowmucheverysitemoved:

```
independent =CollaborativeFCM(n_clusters=3,alpha=0.0,random_state=0).fit(Xs)
collab =CollaborativeFCM(n_clusters=3,alpha=3.0,random_state=0).fit(Xs)
for name,model in ((/span>independent/span>, independent),(/span>alpha =3/span>, collab)):
    print(f/span>{name:12s}: ARIpersite=/span>          + /span>, /span>.join(f/span>{adjusted_rand_score(y, lab):.2f}/span> for lab in model.labels_)
          +f/span>;  membershipchange={np.round(model.collaboration_change_,3)}/span>)

```

Anensembleisconfiguredbyitslibraryanditsconsensusfunction;with`n_clusters=None`itchoosesthenumberofclusters,andstability_curvemeasuresitsreproducibility:

```
ens =FuzzyClusterEnsemble(n_clusters=4,n_estimators=20,sample_fraction=0.3,feature_fraction=0.34,
                           consensus=/span>fcm/span>, random_state=0).fit(X)
members =[adjusted_rand_score(y,U.argmax(axis=1)) for U in ens.base_memberships_]
print(f/span>members: meanARI={np.mean(members):.2f},best={np.max(members):.2f};/span>      f/span>consensus ARI={adjusted_rand_score(y,ens.labels_):.2f}/span>)

```

```
ens =FuzzyClusterEnsemble(n_clusters=None, base_n_clusters=range(6, 13),n_estimators=30,linkage=/span>average/span>,
                           random_state=0).fit(X)
print(f/span>lifetime criterion:{ens.n_clusters_}clusters,ARI={adjusted_rand_score(y,ens.labels_):.2f}/span>)
print(/span>lifetimes ofk=1..8:/span>, np.round(ens.lifetimes_[:8], 3))

```

```
table =stability_curve(X10,n_estimators_grid=(1,3,10,20),n_repeats=5,n_clusters=10,
                        random_state=0,index=fuzzy_adjusted_rand_index)
print(table.round(3))

```

### 12.4Examples

#### 12.4.1Howmanylabels,howmuchweight?

Thetwoparallelbarsof150pointseach(fig.[12.5])aresplitbyFCMacrossthebars(ARI0.39).With10%labeledsamplesandα=1theprototypesmovetowardthebarsandtheARIrisesto0.60;87%ofallsamplesareassignedtotheirclass.Plottedagainstthepositionalongthebars(fig.[12.6]),themembershipsareclearinthemiddleofthebarsanddrifttoward0.5attheirends,wherebothprototypesarealmostequallyfaraway.Attheendssphericalprototypescannottellthebarsapart,andthatiswheretheremainingerrorslie.Thestudyoffig.[12.7]variesthelabelfractionfrom1to30%andtheweight.Uptoα=3morelabelsalwayshelp(α=1:from0.38at1%to0.77at30%),whiletheweightactsnon-monotonically:α=10neverexceeds0.56,andthepaper’sruleα=N∕Nb,whichgivesalargeweightwhenlabelsarescarce,doesnobetterthanα=10upto10%labelsandapproachesα=3onlyat30%(0.69).Thereasonistheweightingin([12.3]):oncethelabeledmembershipsmatchtheirlabels,theirsupervisionweightvanishes,whiletheunlabeledsamplesareweightedby1+α.

![Figure 12.5](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_01_ssfcm_partial_labels_1.png)

Figure12.5.FCMsplitsthetwobarsacross(left);with10%labeledsamples(largemarkers)andα=1thepartitionturnstowardthebars(right).

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/fuzzyclust/blob/gh-pages/notebooks/auto_examples/09_beyond_unsupervised/plot_01_ssfcm_partial_labels.ipynb)[Example `plot_01_ssfcm_partial_labels.py` in the gallery](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_01_ssfcm_partial_labels.html)

![Figure 12.6](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_01_ssfcm_partial_labels_2.png)

Figure12.6.Membershipintheupper-barclusteralongthebars:clearinthemiddle,ambiguousattheends;labeledsamples(black)arepulledtowardtheirlabel.

![Figure 12.7](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_01_ssfcm_partial_labels_3.png)

Figure12.7.Agreementwiththetruebarsagainsttheshareoflabeledsamplesforseveralweightsα:morelabelshelp,andmoderateweightshelpmost.

#### 12.4.2Must-link,cannot-link,andcompetitiveagglomeration

Onthesamebars,50must-linkand50cannot-linkpairsdrawnfromtheclassesaregiven(fig.[12.8]).FCMviolates24ofthem;PCCAwithα=5satisfiesallandreachesanARIof0.95.Thepenaltystudy(fig.[12.9])showsthatthefewerthepairs,thelargerthepenaltyneeded:100pairsofeachkindreachanARIof0.99atα=2,25pairsneedα=10,and10pairsreachonly0.7evenatα=20,althoughninetenthsofthemaresatisfiedalreadyatα=0.5,becauseahandfulofpairscanbehonoredbybendingtheboundarylocally.Theautomaticpenalty,renewedastheFCMtermoverthenumberofconstraints,endsatα=4.3for100pairsandat42for10pairs,andgivesARIsof0.99and0.72.StartedwitheightclustersonthreeGaussiangroups(fig.[12.10]),competitiveagglomerationkeepsalleightforη0≤1,endswithexactlythreeforη0from5to20atthedefaultdecayτ=10,andcollapsestooneclusteratη0=40;alongercompetition(τ=30)shiftsthewindowtowardweakerweights.

![Figure 12.8](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_02_pcca_pairwise_constraints_1.png)

Figure12.8.The24constraintsthatFCMviolates(top)andthepartitionofPCCAwithα=5,whichsatisfiesall100constraints(bottom);green:must-link,vermiliondashed:cannot-link.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/fuzzyclust/blob/gh-pages/notebooks/auto_examples/09_beyond_unsupervised/plot_02_pcca_pairwise_constraints.ipynb)[Example `plot_02_pcca_pairwise_constraints.py` in the gallery](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_02_pcca_pairwise_constraints.html)

![Figure 12.9](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_02_pcca_pairwise_constraints_2.png)

Figure12.9.Agreementwiththeclasses(left)andshareofsatisfiedconstraints(right)againstthepenaltyαfor10to100pairsofeachkind.

![Figure 12.10](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_02_pcca_pairwise_constraints_3.png)

Figure12.10.Competitiveagglomerationfromeightclusters:finalnumberofclustersagainstη0forthreedecays(left)andthethreeclustersfoundwithη0=5(right).

#### 12.4.3Co-clusteringadocument–termmatrix

Asyntheticcorpusof180documentsinfourtopicsof30to60documents,withtopicvocabulariesof15to30termsand20generalterms,hasPoissoncountsofmean3insidethetopicblocksand0.3elsewhere;rowsandcolumnsareshuffled(fig.[12.11],left).FCCMwithλu=0.1andλw=20recoversthetopicsofthedocumentsandofthetopicaltermsexactly(bothARIs1.0),andthematrixreorderedbytheco-clustersshowsthefourblocks(right).Thescaleditemmemberships(fig.[12.12])rankeverytopic’sowntermsbyfrequencyandgivethegeneraltermsamembershipnearzeroinallco-clusters.Thegridstudy(fig.[12.13])showstheunitsofthetwoweightsatwork.Asmallλugivesnearlycrispdocumentmemberships,λu≥1fuzzyones,andλu=3dissolvesthem.Forλwthereisawindow,from20to200forλu≤0.1,belowwhichaco-clusterconcentratesonafewfrequenttermsandabovewhichthetermmembershipsbecomeuniform;thewindowclosesfromaboveasλugrows(20–50atλu=0.3,only20atλu=1).FuzzyCoDoKrecoversthetopicsexactlyforTu≤0.3andeveryTwfrom20to1000,anditsclippeditemmembershipslistthetopicvocabularieswithexactzeroselsewhere(fig.[12.14]).

![Figure 12.11](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_03_fccm_document_term_1.png)

Figure12.11.Ashuffleddocument–termmatrix(left)andthesamematrixreorderedbythefourFCCMco-clusters(right).

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/fuzzyclust/blob/gh-pages/notebooks/auto_examples/09_beyond_unsupervised/plot_03_fccm_document_term.ipynb)[Example `plot_03_fccm_document_term.py` in the gallery](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_03_fccm_document_term.html)

![Figure 12.12](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_03_fccm_document_term_2.png)

Figure12.12.Scaledtermmembershipsofthefourco-clusters:everytopicownsitsvocabulary,andthegeneralterms(rightofthedottedline)belongtonone.

![Figure 12.13](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_03_fccm_document_term_3.png)

Figure12.13.FCCMonagridofthetwoentropyweights:agreementwiththetopics(left)andcrispnessofthedocumentmemberships(right).

![Figure 12.14](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_03_fccm_document_term_4.png)

Figure12.14.FuzzyCoDoK:the40termsoflargestscaledmembership,groupedbyco-cluster.

#### 12.4.4Threecollaboratingsites

Threesitesdescribethesame300objectsinthreegroupswithfeaturespreads0.6,1.2,and1.8,andatthethirdsite15%oftheobjectsaremovedtoanothergroup(fig.[12.15]).Independently,thesitesreachARIsof1.00,0.93,and0.37.Withα=3theclearsitekeepsitspartition,thesecondimprovesto0.98,andthethirdfollowsthemajorityevenonitsmovedobjects(ARI0.98withthecommongroups),sothatitsclustersnowoverlapinitsownfeaturespace.Thestudyoffig.[12.16]showsthefuzzyRandindexbetweeneverypairofsitesrisingmonotonicallywithαtowardone,site3joiningthemajorityfromα≈1,andsite3givinginmost(meanmembershipchange0.13against0.10and0.07);everysitemoves,becauseamembershippulledtowardtheothersisalsoasofterone.Asymmetriccollaborationmatrices,whoseresultstheexampleprints,givetrustselectively:whenonlysite3listens,sites1and2keeptheirindependentpartitionsandsite3iscorrectedalone(ARI1.00);whenonlytheclearsite1listens,itispulledtowardthenoisiersitesanddropsto0.91.

![Figure 12.15](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_04_collaborative_sites_1.png)

Figure12.15.Thethreesitesclusteredindependently(top)andwithcollaborationα=3(bottom);colorsaretheclustersmatchedacrossthesites.

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/fuzzyclust/blob/gh-pages/notebooks/auto_examples/09_beyond_unsupervised/plot_04_collaborative_sites.ipynb)[Example `plot_04_collaborative_sites.py` in the gallery](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_04_collaborative_sites.html)

![Figure 12.16](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_04_collaborative_sites_2.png)

Figure12.16.Againstthecollaborationweight:fuzzyRandindexbetweenthesites(left),agreementofeverysitewiththetruegroups(middle),andmeanmembershipchangeofeverysite(right).

#### 12.4.5Alibrarybeatsasinglerun

Fouroverlappinggroupsinsixdimensionsareclusteredbyanensembleof20FCMmembers,eachseeingtworandomfeaturesand30%ofthesamples(fig.[12.17]).ThemembersreachameanARIof0.37andatbest0.77;theirconsensusreaches0.86,betterthaneverymemberbecausethememberserrindifferentdirections,andclosetothe0.91ofoneFCMrunonalldata.Theco-associationmatrixorderedbytheconsensusshowsthefourblocks.Overthelibrarysize(fig.[12.18]),asinglememberisasweakasany,threetotenmembersbringmostofthegain,andthefiveconsensusfunctionsbehavealike,withsMCLAafewpointsbehindfromtenmemberson.Accuracyneedsgroundtruth,butreproducibilitydoesnot:ontenoverlappinggroupsintheplane,FCMwithtenclusterslandsindifferentlocaloptima,andthefuzzyadjustedRandindexbetweenrepeatedconsensuspartitionsrisesfrom0.62±0.26forsinglerunsto0.86±0.04forlibrariesof20(fig.[12.19]).

![Figure 12.17](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_05_ensemble_consensus_1.png)

Figure12.17.Twentyweakmembersandtheirconsensus:distributionofthememberARIswiththeconsensusandthemembermean(left),co-associationmatrixorderedbytheconsensus(right).

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/fuzzyclust/blob/gh-pages/notebooks/auto_examples/09_beyond_unsupervised/plot_05_ensemble_consensus.ipynb)[Example `plot_05_ensemble_consensus.py` in the gallery](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_05_ensemble_consensus.html)

![Figure 12.18](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_05_ensemble_consensus_2.png)

Figure12.18.ARIoftheconsensusagainstthelibrarysizeforthefiveconsensusfunctions.

![Figure 12.19](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_05_ensemble_consensus_3.png)

Figure12.19.FuzzyadjustedRandindexbetweenrepeatedconsensuspartitionsagainstthelibrarysize:theensemblemakesanunstableclustererreproducible.

#### 12.4.6Choosingthenumberofclustersbythelifetime

Fivegroupsareclusteredby30FCMmemberswith6to12clusterseach(fig.[12.20]).Theaverage-linkdendrogramof1−sklgivesthefive-clusterpartitionalifetimeof0.53,againstatmost0.06foranyothernumber,andtheconsensusrecoversthegroupsexactly.Thetopofthedendrogram(fig.[12.21])showswherethiscomesfrom:belowthebandthegroupsfallapartintothefragmentsthemembersproduced,andaboveitneighboringgroupsmerge.Thestudyoffig.[12.22]variesthemembers’numbersofclustersandthelinkage.Memberswithfewerclustersthangroups(2to4)givethreeclusters,everyover-segmentingrangegivesfivewithaveragelink,andsinglelinkalwaysreturnsonecluster,becausechainsofobjectsbetweenthegroupsmergethematalowheight.Therepetitiononfourandsixgroups,printedbytheexample,findsfourgroupsfromeveryrangeandsixgroupsfrommemberswith6to12or10to20clusters(fivefrommemberswith4to8).

![Figure 12.20](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_06_ensemble_lifetime_1.png)

Figure12.20.Evidenceaccumulationonfivegroups:theconsensuswiththenumberofclusterschosenbythelifetime(left),theco-associationmatrix(middle),andthelifetimesofkclusters(right).

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/fuzzyclust/blob/gh-pages/notebooks/auto_examples/09_beyond_unsupervised/plot_06_ensemble_lifetime.ipynb)[Example `plot_06_ensemble_lifetime.py` in the gallery](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_06_ensemble_lifetime.html)

![Figure 12.21](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_06_ensemble_lifetime_2.png)

Figure12.21.Topoftheaverage-linkdendrogramoftheco-associationdistances;thebandistherangeofthresholdsthatyieldsfiveclusters.

![Figure 12.22](https://complexsystemsintelligence.github.io/fuzzyclust/book/figures/09_beyond_unsupervised/plot_06_ensemble_lifetime_3.png)

Figure12.22.Numberofclusterschosenbythelifetimeagainsttherangeofthemembers’numbersofclusters,foraverageandsinglelink.

### 12.5Furtherreading

PartialsupervisionbylabelsgoesbacktoPedryczandWaletzky[[165]];pairwiseconstraintscombinedwithcompetitiveagglomerationareduetoGrira,Crucianu,andBoujemaa[[166]],andcompetitiveagglomerationitselftoFriguiandKrishnapuram[[167]].Fuzzyco-clusteringwithentropyregularizationwasintroducedbyOh,Honda,andIchihashi[[168]],buildingonMiyamotoandMukaidono[[23]],andthequadraticvariantbyKummamuru,Dhawale,andKrishnapuram[[169]].CollaborativeclusteringisduetoPedrycz[[170]].ClusterensembleswereframedbyStrehlandGhosh[[171]](CSPA,MCLA,andtheMETISgraphpartitionerofKarypisandKumar[[175]]),extendedtosoftpartitionsbyPuneraandGhosh[[172]](sCSPA,sMCLA,ITK),andturnedintoacriterionforthenumberofclustersbyFredandJain[[173]];thespectralpartitioningfollowsNg,Jordan,andWeiss[[174]].PartitionsarecomparedwiththefuzzyRandindicesofHüllermeieretal.[[45]]andCampello[[46]]andthechancecorrectionofHubertandArabie[[44]];thec-meansfunctionalisthatofBezdek[[3]],andJainandDubes[[4]]coverhierarchicalclusteringingeneral.
