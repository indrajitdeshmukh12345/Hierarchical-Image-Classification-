# Beyond The Labels
## A Comparative Study of Local and Global Approaches to Hierarchical Image Classification

**Author:** Indrajit Sangramrao Deshmukh  
**Student ID:** 3300017  
**Supervised by:** Kevin Swingler  
**Date:** April 2026  

**Institution:**  
University of Stirling  
Computing Science and Mathematics  

*Dissertation submitted in partial fulfilment for the degree of Bachelor of Science with Honours in Computing Science.*

---

## Abstract

Modern image classification systems have achieved high accuracy on established benchmarks. However, most assume that all categories are mutually independent and that all misclassifications carry equal consequences. For example, confusing two dog breeds is fundamentally different from confusing a dog with a car, yet conventional flat classifiers penalise both errors identically. This limitation is especially significant in domains like biodiversity monitoring, medical image analysis, and fine-grained species recognition, where catastrophic errors are costly and partial correctness provides valuable information.

This dissertation investigates whether a global multi-head hierarchical approach or a local sequential approach produces superior results in hierarchical image classification, using a flat classifier as a baseline, and establishes appropriate evaluation methods. Three modelling strategies are developed and compared in a controlled experimental framework: a flat species classifier, a multi-head global hierarchical model that predicts all taxonomy levels simultaneously using a shared backbone and a hierarchical consistency loss, and a sequential tree-based model that traverses the taxonomy top to bottom through a cascade of local classifiers. All models use a MobileNetV2 backbone to ensure that performance differences stem from the modelling strategy rather than from feature extraction. Evaluation is performed on a custom dataset of about 42,000 images representing 265 species across a four-level, variable-depth taxonomy, with a class imbalance ratio of 12.8 to reflect real-world annotation constraints.

A principal contribution of this research is the development of an evaluation framework that goes beyond standard per-level accuracy. This framework includes hierarchical set-based precision, recall, and F1 metrics. It also includes depth-aware full-path accuracy, lowest common ancestor (LCA)-based taxonomic distance analysis with structured error type characterisation, and introduces a novel Confidence-Weighted Hierarchical Distance (HCWD) metric. The HCWD metric penalises predictions based on taxonomic severity and model confidence. Experimental results consistently favour the multi-head model. It achieves a hierarchical F1 score of 0.805, a full-path accuracy of 52.96%, a mean taxonomic distance of 1.40, and the lowest catastrophic error rate at 3.7%. The sequential model exhibits a high-variance error profile due to error propagation. Notably, relying on flat metrics alone yields a misleading assessment of model quality. While the flat model performs best at coarse levels, it ranks lowest on all hierarchical measures and produces a negative HCWD score under strong confidence penalisation.

---

## Attestation

I understand the nature of plagiarism, and I am aware of the University's academic integrity policy.

I certify that this dissertation reports original work by me during my honours project.

* **Signature:** Indrajit.d
* **Date:** 15/04/2026

---

## Acknowledgements

I would like to thank Professor Kevin Swingler for his guidance, support, and valuable feedback throughout this project. His expertise and encouragement were essential to the successful completion of this work.

---

## Table of Contents

* Abstract
* Attestation
* Acknowledgements
* Table of Contents
* **1. Introduction**
  * 1.1 Background and Context
  * 1.2 Scope and Objectives
  * 1.3 Achievements
  * 1.4 Overview of Dissertation
* **2. State-of-the-Art**
  * 2.1 Introduction
  * 2.2 Limitations of Flat Image Classification (RQ1)
  * 2.3 Hierarchical Multi-Label Image Classification (RQ1, RQ2)
  * 2.4 Taxonomy and Hierarchy Representation (RQ3)
  * 2.5 Approaches to Hierarchical Classification (RQ2)
    * 2.5.1 Local Approach
    * 2.5.2 Global Approach
    * 2.5.3 Comparative Trade-offs and Implications
  * 2.6 Error Types in Hierarchical Classification (RQ4)
  * 2.7 How are Hierarchical Models Evaluated? (RQ5)
    * 2.7.1 Inadequacy of Traditional (Flat) Metrics
    * 2.7.2 Taxonomy of Hierarchical Evaluation Measures
    * 2.7.3 Path Consistency and Structural Integrity
  * 2.8 Research Gaps (RQ6)
* **3. Methodology**
  * 3.1 Software Libraries and Development Frameworks
  * 3.2 Dataset Construction and Splitting Strategy
  * 3.3 Model Design and Rationale
    * 3.3.1 Flat Model: Baseline without Hierarchical Awareness
    * 3.3.2 Multi-Head Model: Global Approach
    * 3.3.3 Sequential Model: Local Approach
  * 3.4 Evaluation Framework
    * 3.4.1 Standard Per-Level Metrics
    * 3.4.2 Set-Based Metrics
    * 3.4.3 Taxonomic Distance
    * 3.4.4 Custom Hierarchical Confidence Metric (HCWD)
    * 3.4.5 Inference Efficiency
* **4. Results and Discussion**
  * 4.1 Standard Per-Level Accuracy
  * 4.2 Hierarchical Set-Based Metrics and Full-Path Accuracy
  * 4.3 Taxonomic Distance and Error Type Analysis
  * 4.4 Confidence-Weighted Hierarchical Distance
  * 4.5 Inference Efficiency
  * 4.6 Overall Discussion
* **5. Conclusion**
  * 5.1 Summary
  * 5.2 Critical Evaluation of Achievements
  * 5.3 Limitations and Future Work
  * 5.4 Critical Reflection on Project
* **References**

---

## 1 Introduction

### 1.1 Background and Context

Traditional image classification systems assume that all categories are independent and that all misclassifications are equally wrong [2,17], ignoring the hierarchical semantic structures that organise visual categories in reality [3,2,6]. In domains such as biodiversity monitoring and medical image analysis [5,6,7], confusing two related species is fundamentally different from a cross-subtree error, yet flat classifiers penalise both identically [3,4], and standard metrics provide no means to distinguish them [3,8,4]. Within hierarchical classification, two competing paradigms have emerged: local sequential approaches, which traverse the taxonomy top-down through a cascade of specialised classifiers, and global multi-head approaches, which learn all levels simultaneously through a shared backbone, but fair empirical comparisons between them under identical conditions remain rare, and the metrics used to evaluate both rely predominantly on measures that reward neither taxonomic proximity nor prediction confidence. This dissertation addresses both gaps.

### 1.2 Scope and Objectives

This dissertation examines whether a global multi-head or a local sequential hierarchical approach to image classification yields superior outcomes, and how these outcomes should be evaluated. The scope is defined by three objectives:

1. **Model Design & Controlled Comparison:** To design and implement three representative models: a flat baseline, a global multi-head hierarchical model, and a local sequential tree-based model. All models are developed under a controlled experimental setup with an identical shared backbone, ensuring that observed performance differences are attributable to the hierarchical modelling strategy rather than to differences in feature extraction capacity.
2. **Evaluation Framework Development:** To develop and apply a comprehensive evaluation framework that uses a realistic evaluation dataset reflecting real-world challenges and extends beyond per-level accuracy to include set-based hierarchical metrics, taxonomic distance analysis with error-type characterisation, and a novel confidence-weighted metric.
3. **Empirical Trade-off Analysis:** To carry out a systematic empirical comparison that produces useful findings on the trade-offs across hierarchical modelling paradigms, thereby contributing to the limited literature comparing local and global approaches under identical conditions.

### 1.3 Achievements

All three objectives were achieved. Three models were implemented, each utilising a MobileNetV2 backbone within a unified training configuration. A custom dataset of approximately 42,000 images was constructed with a four-level tree taxonomy, variable depth, and a high imbalance ratio of 12.8. A five-measure evaluation framework was implemented and applied consistently across all models. Empirical results indicate that the multi-head model outperformed both alternatives on all hierarchical measures, achieving a hierarchical F1 score of 0.805, full-path accuracy of 52.96%, mean taxonomic distance of 1.40, and the lowest catastrophic error rate of 3.7%. The analysis shows flat metrics alone provide a systematically misleading assessment of hierarchical model quality. This validates the need for the comprehensive evaluation framework introduced in this project. The proposed HCWD metric differentiates models in ways that distance-based metrics cannot, by revealing a model's tendency toward confident but taxonomically distant predictions.

### 1.4 Overview of Dissertation

Chapter 2 reviews the state of the art in hierarchical image classification, covering the limitations of flat classification, hierarchical modelling paradigms and their trade-offs, dataset and taxonomy design, error types in hierarchical settings, evaluation methodology and its limitations, and remaining research gaps. Building on this foundation, Chapter 3 presents the methodology, comprising dataset construction, model design for all three architectures, and the evaluation framework. Subsequently, Chapter 4 presents and discusses results across all metrics. Finally, Chapter 5 concludes with a summary of achievements, critical evaluation against objectives, limitations, directions for future work, and reflection on the project process.

---

## 2 State-of-the-Art

This section examines recent research in image classification, with a particular emphasis on hierarchical methods. It begins by outlining traditional flat classification and its limitations, then introduces hierarchical classification as a more adaptable alternative. Subsequently, the main categories of hierarchical models, namely local (sequential) and global (multi-head), are reviewed, with attention to their respective strengths and weaknesses. The section further addresses the challenges associated with evaluating these models, identifies significant gaps in the existing literature, and explains the motivation for this dissertation's contribution.

### 2.1 Introduction

To provide a structured and critical understanding of existing work, this review is organised around a set of guiding research questions:

* **RQ1:** Why is flat classification insufficient for complex real-world tasks?
* **RQ2:** What hierarchical model architecture exists, and what are its trade-offs?
* **RQ3:** How are hierarchical datasets and taxonomies constructed, and how realistic are they?
* **RQ4:** What are the different types of errors that occur in hierarchical classification settings?
* **RQ5:** How are hierarchical models evaluated, and what are the limitations of existing metrics?
* **RQ6:** What gaps remain in current research, particularly in evaluation, dataset design, and fair comparison of models?

The following sections critically analyse existing work in relation to these questions and highlight how they inform the design of this dissertation.

### 2.2 Limitations of Flat Image Classification (RQ1)

Flat classification is defined as the task of assigning a single label to an instance, choosing from a set of categories that do not overlap or relate to each other [9,8]. This method remains the most prevalent paradigm in computer vision, and has been widely adopted across domains, including medical image diagnosis [10], plant disease detection [7], and intelligent transportation [11]. While this method works well in many situations, it struggles with large, complex, and high-dimensional datasets [3,12].

Flat classification has a major drawback: it does not recognise similarities between related classes because it ignores the natural semantic connections between object categories. Without using the structure found in class taxonomies, flat models miss out on important context. This makes them harder to interpret, especially when mistakes happen. If a flat model gets a species wrong, its prediction is often useless. Furthermore, as the number of classes increases, the flat model becomes less accurate due to feature overlap and blurred class boundaries [3,12].

However, flat classification still works well when there are few labels or when hierarchical relationships are not clearly defined. Limitations of flat models depend on the context and are not always a problem. Still, in fields with strong semantic relationships, these limits make a good case for using hierarchical approaches, which help answer RQ1.

### 2.3 Hierarchical Multi-Label Image Classification (RQ1, RQ2)

By making predictions at multiple semantic levels within a hierarchy, hierarchical multi-label image classification (HMIC) overcomes the limitations of flat-label classification. HMIC models generate a series of labels or several hierarchical predictions for each object rather than a single output. This method follows the natural progression of categories from broad to specific in a taxonomic tree [4].

This method has several important advantages. It makes models easier to understand by aligning their decision-making processes with logical, human-friendly sequences. This is particularly useful in domains such as medicine, where medical judgments are supported by hierarchical models' ability to distinguish between general sickness categories and specific subtypes [5]. Additionally, hierarchical classification algorithms are effective at managing uncertainty. For instance, in wildlife photography, when details are unclear, such as with a far-off bird, a hierarchical model can still give a general prediction like "Bird" even if it cannot identify the exact species [13].

More recent advances have further strengthened the theoretical foundations of HMIC. [14] introduced an adaptive hierarchical loss that explicitly enforces parent-child and sibling consistency, ensuring that predictions respect the structural constraints of the taxonomy. A key insight emerging from this line of research is the utility of probability aggregation as a principled mechanism for deriving hierarchical predictions from leaf-level outputs [14]. As illustrated in Figure 1, by using the species-level SoftMax outputs as the starting point, the model adds up the probabilities of related species to estimate broader categories such as genus or family.

> **Figure 1.** Illustration of Probability aggregation mechanism for hierarchical prediction, reproduced from [14]: Species SoftMax probabilities ($\sum=1$) are grouped and summed via a sum rule to derive Genus probabilities ($\sum=1$).

While hierarchical classification solves many problems found in flat models, it introduces new challenges, especially in how models are designed and evaluated. These issues will be discussed in later sections. To fully understand how these models work and what their limits are, it is important to examine how taxonomies are defined and how hierarchical relationships are represented within them.

### 2.4 Taxonomy and Hierarchy Representation (RQ3)

The foundation of any HMIC system is the taxonomy, a hierarchical structure that organises classes based on "IS-A" (hypernym-hyponym) relationships. These taxonomies typically adopt one of two topological structures: a tree or a directed acyclic graph (DAG) [21,4,8]. In a tree structure, each child node is associated with a single parent node, resulting in a unique path from the root to any given node. In contrast, a DAG permits a node to have multiple parent nodes. Although widely used hierarchical datasets like ImageNet [26] have a DAG structure (Figure 2), trees are the most used structures in the literature due to their relative simplicity [4].

#### Figure 2: Characteristics of Common Hierarchical Datasets Used in Recent Research

| Dataset | Images (approx.) | Hierarchy depth | Balance | Hierarchy Type (Tree/DAG) |
| :--- | :--- | :--- | :--- | :--- |
| **ImageNet-1K (ILSVRC)** [26] | 1,281,167 train; 50k val; 100k test (~1.43M total) | WordNet synset tree: variable depth (2–10+ levels); flat 1K subset used for classification | Moderately imbalanced at full scale; ILSVRC subset roughly balanced | DAG |
| **CIFAR-100** [27] | 60,000 total (50k train, 10k test) | Fixed 2-level hierarchy (superclass $\rightarrow$ fine class); no deeper levels | Exactly balanced by construction | Tree |
| **BREEDS (from ImageNet)** [28] | ~200k–400k depending on variant (ImageNet-1K subset) | Multi-level groupings: depth $>2$, varies by taxonomy | Intentionally imbalanced | Tree |
| **iNaturalist 2018 (iNat2018)** [29] | 437,513 train; 24,426 val; 149,394 test (~611k total) | Full biological taxonomy: variable depth | Strongly imbalanced; long-tailed species distribution | Tree |
| **CUB-200-2011** [30] | 11,788 bird images | Flat labels; augmented with genus/family taxonomies giving 3–4 levels with variable depth | Roughly balanced with some variation | Tree |
| **Stanford Cars** [32] | 16,185 images | Flat categories: hierarchy (brand $\rightarrow$ model $\rightarrow$ year) imposed via metadata, depth 2–3 | Mild imbalance | DAG in principle (models can inherit brand, body-type, etc.), but usually simplified to TREE |
| **MIMIC-CXR** [31] | 371,920 chest x-rays images | Botanical/clinical taxonomy (family $\rightarrow$ genus $\rightarrow$ species), depth 3+ with variability | Long-tailed and imbalanced by frequency | DAG |

An important aspect of hierarchical representation is the depth of labelling. Classification tasks are commonly categorised as either **mandatory leaf-node prediction (MLNP)**, also known as full depth labelling, where each instance must be classified to a leaf node, or **non-mandatory leaf-node prediction (NMLNP)**, also referred to as partial depth labelling, which permits classification to stop at an internal node [8,4]. Non-mandatory predictions are particularly useful when the confidence in a prediction at a given level falls below a specified threshold, ensuring that the system provides only reliable information to the user.

Real-world hierarchical taxonomies are rarely uniform: they are typically imbalanced, display significant variation in hierarchical depth, and include branches where highly specific categories extend much deeper than others. As indicated in Figure 2, most publicly available hierarchical datasets exhibit this natural imbalance, characterised by uneven class distributions and path lengths. Despite this, much of the existing literature [15,16,9,17] evaluates hierarchical classification models using balanced or highly curated subsets of these benchmark datasets, where depth is artificially fixed, and taxonomy is simplified. Although such curated benchmarks provide controlled experimental conditions, they do not capture the structural and statistical complexity inherent in real-world taxonomies. These findings directly address RQ3 and underscore the necessity for a more realistic dataset design. Consequently, this dissertation employs a custom dataset featuring class imbalance and variable hierarchical depth.

The structure and properties of the taxonomy directly influence the design of hierarchical classification models. Different modelling approaches make different assumptions about hierarchy structure, prediction depth, and label dependencies. These assumptions give rise to several methodological paradigms, which are discussed in the following section.

### 2.5 Approaches to Hierarchical Classification (RQ2)

Hierarchical classification methods are commonly categorized into two main paradigms: local approaches and global approaches [4].

#### 2.5.1 Local Approach

The local classifier approach decomposes the hierarchical task into a series of smaller sub-tasks. This method involves training a set of local classifiers, each responsible for a specific region of the hierarchy [4]. Two common variations exist:

* **Local Classifier per Parent Node (LCPN):** This variation trains a multi-class classifier for each parent node to distinguish among its child nodes. The sequential model proposed in this dissertation follows this approach [4].
* **Local Classifier per Level (LCL):** This variation trains a multi-class classifier for each level of the hierarchy to predict classes at that level [4].

Inference in sequential models typically follows a top-down, greedy approach. A test instance is first processed by the root classifier; the resulting prediction determines which specialised sub-classifier is used next, and this process continues recursively down the hierarchy [17]. These models suffer from a significant drawback: **error propagation**. If a high-level classifier makes an incorrect prediction, the error is propagated downward, and the model cannot recover at finer levels [17,16,18]. This issue is particularly severe in deep or imbalanced hierarchies, where early-stage errors can eliminate entire subtrees of correct labels.

Additionally, in non-mandatory leaf node prediction (NMLNP) settings, the use of decision thresholds can prevent certain classifiers from activating when their confidence scores do not exceed the predefined threshold. As a result, these instances are not propagated to subsequent levels of the hierarchy, leading to incomplete or prematurely terminated label assignments. Consequently, it reduces error propagation [4].

Despite these limitations, local approaches provide notable advantages in terms of modularity and scalability [4]. New classes can be incorporated by training only the affected sub-classifiers, eliminating the need for full model retraining. This characteristic is particularly advantageous in dynamic or evolving taxonomies. However, this scalability increases computational complexity during inference, as multiple classifiers must be evaluated sequentially.

#### 2.5.2 Global Approach

The multi-head approach, or global classifier approach, trains a single, comprehensive model to predict classes across the entire taxonomy at once [18,3]. This is often achieved using a multi-output architecture where a shared backbone (typically a CNN or Transformer) extracts features that are then processed by multiple output "heads," each corresponding to a different level of the hierarchy [13]. Notable examples include Branch Convolutional Neural Networks (B-CNN) [9], and modern approaches like H-CAST [13], which pair semantic accuracy with internal visual consistency.

Global models are generally less computationally expensive than sequential models because they consist of a single network rather than a cascade of potentially hundreds of classifiers [8,18]. They also avoid the problem of error propagation, as predictions at different levels can inform one another during training [8,18]. However, multi-head models are susceptible to **inconsistent predictions** [4]. Since the output heads are often independent, a model might predict a fine-grained category (for example, "Siamese Cat") that does not belong to the predicted parent category (for example, "Dog"). This issue necessitates the use of custom loss functions or post-processing constraints to enforce hierarchical consistency [5,8].

> **Figure 3.** Architectural overview of flat, global, and local approaches to hierarchical classification:
> * **Flat Approach:** Evaluates only across the leaf-level classes (`Cat`, `Dog`, `Rose`) in a single flat layer.
> * **Global Approach:** Evaluates the entire hierarchy (`Root`, `Animal`, `Plant`, `Cat`, `Dog`, `Rose`) simultaneously within a single unified model scope.
> * **Local Approach:** Uses separate localized classifiers scoped per parent node (`Root` $\rightarrow$ `Animal`/`Plant`; `Animal` $\rightarrow$ `Cat`/`Dog`; `Plant` $\rightarrow$ `Rose`).

#### 2.5.3 Comparative Trade-offs and Implications

The analysis above highlights that the choice between local and global approaches is not merely a matter of architectural preference, but a reflection of deeper trade-offs:

* **Error Handling:** Local models are affected by error propagation, whereas global models are prone to prediction inconsistency.
* **Hierarchy Modelling:** Local approaches represent the hierarchy explicitly by decomposing the problem into smaller decisions that follow the taxonomy structure [4]. Each component of the model focuses on a specific level or branch, embedding the hierarchy directly into the prediction process. However, this understanding is limited to local regions and does not capture relationships across the entire structure [18]. In contrast, global approaches learn from the entire dataset using a single model [4]. They do not explicitly follow the hierarchy step by step, but instead learn patterns across all labels simultaneously. Consequently, hierarchical relationships are learned indirectly through shared features rather than being strictly enforced by the model structure.
* **Scalability:** Local models are more adaptable to changes in taxonomy, while global models require retraining when the taxonomy is updated.
* **Learning Capacity:** Global models benefit from shared representations, whereas local models may overfit to specific regions of the hierarchy [17].

These trade-offs are further complicated by the characteristics of real-world datasets (RQ3), which often exhibit imbalance and variable depth. Consequently, the relative performance of these approaches is highly context-dependent, and conclusions drawn from simplified benchmark datasets may not generalise to practical applications.

This analysis directly addresses RQ2 and provides the rationale for the comparative evaluation conducted in this dissertation.

### 2.6 Error Types in Hierarchical Classification (RQ4)

Before we discuss the evaluation of HMIC models, it is important to have a nuanced understanding of different types of errors in a hierarchical multilabel setting.

Unlike flat classification, where all errors are treated as equally wrong, HMIC identifies different degrees and types of mistakes based on the label structure (Figure 4):

* **Generalisation (Under-specialisation) Error:** This occurs when the model predicts a class that is more generic than the true most specific label. For example, predicting "Animal" $\rightarrow$ "Cat" and stopping early when the correct label is "Siamese Cat" [3].
* **Specialisation (Over-specialisation) Error:** This occurs when the model predicts a class that is more specific than the true known label [3]. This is often considered less severe in fields like biology, where it may represent a "discovery" of a deeper class not yet officially annotated [19].
* **Sibling (Distance) Error:** The model confuses the true class with a "sibling" node under the same parent (e.g., predicting "Bombay Cat" instead of "Siamese Cat" under "Cat"). These are often viewed as "near-misses" and are penalised less than more distant errors [4].
* **Inconsistency Error (Logical Jumps):** This error happens when a predicted child node is not a descendant of the predicted parent node (e.g., predicting `Animal` $\rightarrow$ `Flowering plant` $\rightarrow$ `Siamese Cat`), violating the fundamental constraints of the taxonomy [13].
* **Severe (Catastrophic) Error:** This refers to mistakes that involve different subtrees entirely, such as mistaking a person or animal for a plant or non-living object (`Plant` $\rightarrow$ `Flowering Plant` $\rightarrow$ `Rose` when true is `Animal` $\rightarrow$ `Cat` $\rightarrow$ `Siamese Cat`) [4].

> **Figure 4.** Types of hierarchical classification errors illustrating True Label (`Animal` $\rightarrow$ `Cat` $\rightarrow$ `Siamese Cat`) compared against Generalisation Error (missing leaf prediction), Specialisation Error (overshooting to `Bombay Cat`), Sibling Error (`Bombay Cat` instead of `Siamese Cat`), Inconsistency Error (`Animal` $\rightarrow$ `Flowering plant` $\rightarrow$ `Siamese Cat`), and Severe Error (`Plant` $\rightarrow$ `Flowering Plant` $\rightarrow$ `Rose`).

These diverse error types illustrate that not all misclassifications are equally severe in hierarchical settings. As a result, traditional evaluation metrics are insufficient, necessitating specialised evaluation frameworks that account for hierarchical structure and error severity.

### 2.7 How are Hierarchical Models Evaluated? (RQ5)

Hierarchical models are evaluated differently from flat classifiers because they must account for label relationships and the severity of structured errors.

#### 2.7.1 Inadequacy of Traditional (Flat) Metrics

Traditional "flat" metrics, most notably accuracy, precision, recall, and F-measure, are widely considered inadequate for hierarchical problems [2,21]. These metrics rely on a pass/fail scoring that treats a semantically minor mistake (e.g., sibling error) identically to a catastrophic error (e.g., mistaking a person for a non-living object) [1]. Furthermore, flat metrics ignore the fact that classification difficulty typically increases with depth [22], assuming misclassification costs are independent of a label's position in the hierarchy. Furthermore, research indicates that the use of flat measures can misleadingly suggest that flat classifiers outperform hierarchical ones, often because flat metrics do not reward taxonomic proximity [4,3].

#### 2.7.2 Taxonomy of Hierarchical Evaluation Measures

Traditional performance measures for hierarchical classification are generally categorised into four types: distance-based, depth-dependent, semantics-based, and hierarchy-based [21]. Contemporary literature has sought to unify these into two primary families, pair-based and set-based measures [3].

* **Distance-based (Pair-based) Measures:** These quantify error using the Lowest Common Ancestor (LCA), which is the most specific shared node between predicted and ground-truth classes [1]. By calculating metrics such as Average Hierarchical Distance (AHD), researchers can quantify the severity of mistakes; a shallow LCA indicates a catastrophic error [1], which is more severe than a deep-level "sibling error." Other prominent examples include Mistake Severity (MS) and $F_{LCA}$ (LCA-based F1). However, these metrics are often confidence blind. They treat a prediction with 40% certainty identical to one with 99% certainty, failing to penalise the model for being "assertively wrong."
* **Hierarchy-based (Set-based) Measures:** Metrics such as hierarchical precision ($hP$), hierarchical recall ($hR$), and hierarchical F-measure ($hF$) extend standard precision and recall by evaluating the entire ancestral path [3]. While these are often recommended for their lack of subjective parameters [4], these metrics have been criticised for producing artificially inflated scores. By incorporating every ancestor into the evaluation set, the accuracy gained from identifying broad, high-level categories can overshadow significant failures at the leaf level, giving a misleading impression of overall model performance [3]. Furthermore, these metrics exhibit poor over-specialisation error handling, as they rely on set overlap rather than structural distance, making them unable to distinguish between a prediction that is merely too specific and one that is categorically incorrect [3].

#### 2.7.3 Path Consistency and Structural Integrity

For hierarchical models, particularly those using Global classification strategies, maintaining hierarchical consistency is vital. Evaluation frameworks now emphasise:

* **Tree-based InConsistency Error (TICE):** This evaluates the frequency of "logical jumps" in predictions. Specifically, this measures how frequently a model predicts a child node that is not a descendant of its predicted parent, violating basic taxonomic constraints regardless of label accuracy [20].
* **Full-Path Accuracy (FPA):** Proposed as a rigorous primary metric that marks a prediction as positive only if it is both correct and consistent across every level of the taxonomy [13]. It is a rigorous measure of robustness and is often compared against the TICE.

In real-world scenarios, particularly with variable hierarchical depth, it is vital to incorporate model confidence into the evaluation. For non-mandatory leaf node prediction, systems may implement decision thresholds (see Section 2.5.1). Furthermore, while these metrics identify structural failures, they do not account for the probabilistic weight behind the failure. A model that violates TICE with low confidence is a candidate for prediction suspension; a model that violates it with high confidence suggests a fundamental collapse of the feature space.

Most modern metrics [3,21], including ranking-based measures like HOPS [2] or semantic measures like CHAMP [23], treat the final label as a "hard" output. They do not sufficiently penalise "hallucinations" where the model is statistically certain of a taxonomically distant class. This necessitates a new paradigm of evaluation: a metric that scales the hierarchical distance of an error by the model's confidence in that error.

### 2.8 Research Gaps (RQ6)

Given the limitations discussed earlier, several important research gaps remain in hierarchical image classification. These gaps are connected and come from issues with dataset design, model evaluation, and the lack of thorough comparative studies. Solving these problems is key to making hierarchical classification more useful in real-world situations.

1. **Lack of Variable-Depth Evaluation:** Most prior work relies on highly curated versions of benchmark datasets (e.g., CUB-200 [30] and ImageNet [26]) with fixed hierarchical depths. This approach fails to capture the variability present in real-world taxonomies, which are often uneven and have variable depths. More research is needed to test HIC models on datasets that more accurately reflect these real-world complexities.
2. **Confidence-Aware Metrics:** Although basic $hP/hR$ metrics are widely used, there are no standard ways to combine prediction confidence with hierarchical performance. Most current metrics treat all predictions above a certain threshold the same and do not consider how confident the model is or how that relates to the structure of the classification [3,21].
3. **Distance-Based Evaluation in Multi-Label Settings:** While distance metrics exist for single-path trees, defining and calculating the distance between predicted and true classes in multi-label, NMLNP, or variable-depth scenarios remains an open and mathematically complex challenge.
4. **Limited Fair Comparisons:** There is a notable lack of comprehensive empirical studies that perform a fair comparison between sequential (local) and multi-head (global) paradigms using identical backbones and datasets. Many studies compare a new hierarchical method only against a flat baseline rather than against other established hierarchical approaches [16,23,15,6].

---

## 3 Methodology

### 3.1 Software Libraries and Development Frameworks

The project was implemented entirely in Python, chosen for its extensive ecosystem of scientific computing libraries and support for deep learning research. TensorFlow was employed as the primary framework for constructing and training hierarchical classification models, offering the flexibility necessary for implementing multi-head architectures, custom loss functions, and reproducible training pipelines. Scikit-learn provided complementary machine learning utilities for data splitting, label preprocessing, and baseline comparisons, thereby ensuring methodological consistency across experiments. Visualisation and diagnostic analyses were performed using Matplotlib, facilitating clear plotting of training curves, hierarchical error distributions, and evaluation results.

### 3.2 Dataset Construction and Splitting Strategy

The dataset was constructed [25] to reflect the structural and statistical properties commonly observed in real-world hierarchical image classification tasks. About 42,000 images of 265 species were collected from public sources such as [24], [32], and other online repositories. This approach helped ensure good coverage across different hierarchical categories.

The dataset uses a tree-based taxonomy. Each node has a single unique path to the root, forming a clear 'IS-A' relationship. This tree structure was chosen because it is easy to interpret and efficient to compute, even though Directed Acyclic Graphs (DAGs) could offer more flexibility.

One important feature of the dataset is class imbalance, which becomes more noticeable at deeper taxonomic levels. Higher-level categories have more samples, while specific species often have fewer, leading to an uneven distribution. On average, there are 142 samples per species, with a maximum of 618 and a minimum of 48, giving an imbalance ratio of 12.8. This imbalance matters in hierarchical classification because errors are more likely at deeper levels with fewer examples. Instead of balancing the dataset with oversampling or augmentation, the imbalance was kept to reflect real-world conditions and to test how different models handle it.

In addition to imbalance, the dataset exhibits variable hierarchical depth (ranging from level 2 to 4), meaning that not all samples are annotated to the same level of hierarchy. Some images terminate early in the hierarchy, lacking labels at deeper levels. This reflects practical limitations in data annotation, where fine-grained labels may be unavailable or ambiguous.

> **Figure 5.** Taxonomic tree structure of the custom dataset used in this study across four levels:
> * **Level 1:** `Animal`, `Plant`, `Vehicle`
> * **Level 2:** `Cat`, `Dog`, `Arthropods` (under Animal); `Trees`, `Flowering plant` (under Plant); `Bus` [leaf], `Truck` [leaf], `Cars` (under Vehicle)
> * **Level 3:** `Sphynx cat` [leaf], `Bombay cat` [leaf], `Papillon` [leaf], `Spider` [leaf], `Celtis sinensis` [leaf], `Rose` [leaf], `Sedan`, `SUV`
> * **Level 4:** `BMW series 3` [leaf], `Dodge SUV 2007` [leaf]

To ensure compatibility with fixed-depth model architectures, all label paths are standardised to a maximum depth of four levels. Shorter paths are padded with a placeholder token (`"UNK"`), allowing the hierarchy to be represented as a consistent structure while still preserving information about missing labels. This design ensures that models can be trained on uniform inputs without discarding partially annotated data. However, treating `"UNK"` as a standard class during evaluation would introduce bias, as it does not represent a meaningful semantic category. Therefore, a distinction is made between training and evaluation. During training, `"UNK"` is included in the label space so that the model can learn to handle missing information. During evaluation, `"UNK"` labels are excluded from metric computation by masking them out. This ensures that performance metrics reflect only meaningful predictions and are not artificially inflated or penalised by structural padding.

Before training, all images go through the same preprocessing steps to match the needs of the chosen backbone model. Each image is resized to $224 \times 224$ pixels, with padding added to keep the original aspect ratio and avoid distortion. Images are converted to RGB format for consistency, and pixel values are normalised using the MobileNetV2 preprocessing scheme. This standardisation helps ensure stable training and makes sure that any performance differences come from the model architecture, not from differences in the input data.

To provide transparency and contextual grounding, the dataset design is supported by three key artefacts:
1. **Figure 6:** A class distribution plot illustrating the long-tail imbalance across the 265 species (ranging from 48 to 618 images per species).
2. **Figure 5:** A taxonomy diagram visualising the hierarchical structure across levels 1–4.
3. **Figure 2:** A comparative table of alternative benchmark datasets excluded due to computational scope.

#### Figure 7: Dataset Split Summary

| Split | Proportion | Species | Images | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **TRAIN** | 60% | 265 | 22,308 | Model training |
| **CV** | 15% | 265 | 5,478 | Cross-validation during training |
| **EVAL** | 15% | 265 | 5,478 | Hierarchical evaluation |
| **TEST** | 10% | 265 | 4,094 | Held-out test set |
| **NOVEL** | — | 29 | 4,527 | Excluded (deprioritised due to time limits) |

The dataset is split using a species-aware method: images are grouped by species first, then divided into training, validation, evaluation, and test sets. This keeps the class distribution balanced in each split and avoids having near-duplicate images in different sets. The original plan included holding out some species (`NOVEL`) to test generalization to new classes, but this was not done because of time limits and a change in focus.

### 3.3 Model Design and Rationale

To investigate how hierarchical structure affects image classification, three different modelling approaches were developed and tested: a flat baseline model, a multi-head hierarchical model, and a sequential tree-based model. Each model represents a different way of handling hierarchy, so they can be compared in a structured way, following established methods in the literature.

To make the comparison fair, all models use the same feature extraction backbone. Specifically, MobileNetV2, a convolutional neural network (CNN) architecture pretrained on ImageNet, is used with frozen weights in all experiments. This choice is practical because MobileNetV2 balances performance and efficiency [17], which is important for a project with limited resources. Methodologically, using the same backbone means that any performance differences come from the hierarchical modelling approach, not from feature extraction. Other architectures, such as ResNet and EfficientNet, were considered; however, their significantly larger parameter sizes and computational requirements made them unsuitable for this project.

All models are trained under a consistent configuration:
* **Input size:** $224 \times 224 \times 3$
* **Batch size:** $32$
* **Learning rate:** $1 \times 10^{-4}$ with the Adam optimiser
* **Maximum hierarchy depth:** $4$ levels
* **Training epochs:** $10$ epochs

#### 3.3.1 Flat Model: Baseline without Hierarchical Awareness

The flat model produces a single SoftMax output over all species and does not use any hierarchical information during training. Its architecture (Figure 9) consists of:
`Input (224x224x3)` $\rightarrow$ `MobileNetV2 (Pretrained ImageNet weights, Frozen)` $\rightarrow$ `Global Average Pooling 2D` $\rightarrow$ `Dense (512, activation="relu")` $\rightarrow$ `Dropout (0.5)` $\rightarrow$ `Softmax Output`.

The main reason for including this model is to set a lower bound for performance. By ignoring the hierarchy entirely, it allows us to quantify whether incorporating hierarchical structure provides measurable benefits.

Although the flat model does not use the hierarchy during training, hierarchical predictions are still needed for evaluation because set-based and distance-based metrics work across multiple levels. To compare fairly with hierarchy-aware models, inspired by prior work [20], hierarchical outputs are created during evaluation using bottom-up probability aggregation (see Section 2.3). The implemented code for probability aggregation is shown in Figure 8.

```python
# Figure 8. Implementation of hierarchical probability aggregation.
def aggregate_to_level(probs, level, level_class_to_species_indices, level_encoders):
    num_classes_at_level = len(level_encoders[level])
    if num_classes_at_level == 0:
        return np.zeros(0), -1, "UNK"
    aggregated = np.zeros(num_classes_at_level)
    for class_name, species_indices in level_class_to_species_indices[level].items():
        if class_name not in level_encoders[level]:
            continue
        class_idx = level_encoders[level][class_name]
        if class_idx >= num_classes_at_level:
            continue
        # Sum probabilities of species in this class
        valid_indices = [idx for idx in species_indices if 0 <= idx < len(probs)]
        if valid_indices:
            aggregated[class_idx] = np.sum(probs[valid_indices])
    if num_classes_at_level > 0:
        predicted_class_idx = np.argmax(aggregated)
        # Get class name from decoder
        if predicted_class_idx in level_decoders[level]:
            predicted_class_name = level_decoders[level][predicted_class_idx]
        else:
            predicted_class_name = "UNK"
    else:
        predicted_class_idx = -1
        predicted_class_name = "UNK"

    return aggregated, predicted_class_idx, predicted_class_name
```

#### 3.3.2 Multi-Head Model: Global Approach

The multi-head model predicts all levels of the taxonomic hierarchy at once in a single forward pass. Its architecture (Figure 10) shares the same trunk (`Input (224x224x3)` $\rightarrow$ `MobileNetV2 Frozen` $\rightarrow$ `Global Average Pooling 2D` $\rightarrow$ `Dense (512, relu)` $\rightarrow$ `Dropout (0.5)`) branching into four parallel SoftMax output heads (`L1`, `L2`, `L3`, `L4`).

A deliberate design choice in this model is the inclusion of an explicit `"UNK"` class at each hierarchical level. This is because not all taxonomic paths go to level four, so some samples only have labels at higher levels. Instead of removing these samples or cutting the hierarchy short, `UNK` is used as a target label where no assignment exists, so all samples can be used in training. The model is trained as a fixed four-level classifier, but the taxonomy itself has variable depth. Unlike strict non-mandatory leaf-node prediction (NMLNP), the model always predicts at all four levels, and predicting `UNK` at one level does not stop valid predictions at deeper levels. Moreover, because the model's heads are independent, it can make inconsistent predictions.

To address the inconsistency problem and to fully incorporate hierarchy in the model during learning, a custom global hierarchical penalty loss was implemented that explicitly penalises predictions which violate the known taxonomic structure.

The idea is simple: for each pair of levels in the hierarchy, only certain parent-child class combinations are valid. For example, if a species is predicted as an animal at level 1, it should not be assigned to a child class that only belongs under Plants. Standard cross-entropy loss does not prevent this because each head predicts independently.

The penalty term addresses this by operating directly on the predicted probability distributions. At each adjacent pair of levels, the model outputs a probability over parent classes and a probability over child classes. The penalty is computed as the total probability mass the model places on invalid parent-child combinations. Concretely, for each possible parent-child pair, the joint probability is approximated by multiplying the parent's predicted probability by the child's predicted probability. If that pair is taxonomically invalid, determined by a binary mask derived from the observed training taxonomy, this joint probability contributes to the penalty. The code computes the outer product of the full parent and child probability vectors, producing a `(batch, P, C)` matrix of all parent-child pair probabilities simultaneously, then masks out the valid ones and sums the remainder. This is mathematically equivalent to:

$$\mathcal{L}_{\text{penalty}} = \alpha \sum_{p=1}^{P} \sum_{c=0}^{C} Y_{p} \cdot Y_{c} \cdot \mathbb{1}[(p,c) \text{ is invalid}]$$

Where $Y_{p}$ and $Y_{c}$ are the predicted probabilities for parent class $p$ and child class $c$ respectively, and $\alpha$ is a scalar weight (set to $0.5$) controlling the strength of the constraint. This penalty is computed for all three adjacent level pairs ($L_1 \rightarrow L_2$, $L_2 \rightarrow L_3$, $L_3 \rightarrow L_4$) and summed together. The total training loss is therefore:

$$\mathcal{L}_{\text{Total}} = \sum_{k=1}^{4} \mathcal{L}_{\text{CE}}^{(k)} + \sum_{j=1}^{3} \mathcal{L}_{\text{penalty}}^{(j)}$$

Where $\mathcal{L}_{\text{CE}}$ is the standard cross-entropy loss and $\mathcal{L}_{\text{penalty}}$ is the hierarchical penalty. This approach encourages the model to focus on valid hierarchical paths instead of maximising accuracy at each level separately. The penalty softly discourages invalid combinations, helping the model learn consistent hierarchical representations during training. This makes the multi-head model a globally constrained hierarchical classifier that enforces structure during training. Implementation details, including the hierarchical mask and custom loss function, are shown in Figure 11 and Figure 12.

```python
# Figure 11. Implementation of hierarchical penalty loss
def hierarchical_penalty_loss(parent_probs, child_probs, mask, weight=0.5):
    """
    Penalise probability mass assigned to invalid parent-child pairs.
    parent_probs: (batch, P)
    child_probs:  (batch, C)
    mask: (P, C) with 1 for valid edges, 0 for invalid.
    """
    parent_probs = tf.expand_dims(parent_probs, 2)  # (batch, P, 1)
    child_probs = tf.expand_dims(child_probs, 1)    # (batch, 1, C)

    invalid = 1.0 - mask                            # (P, C)
    penalty = parent_probs * child_probs * invalid  # (batch, P, C)

    return weight * tf.reduce_sum(penalty, axis=[1, 2])  # (batch,)
```

```python
# Figure 12. Implementation of parent-child mask
def build_parent_child_masks(encoders, data, max_depth):
    """
    parent_child_masks[level][parent_idx, child_idx] = 1 if valid edge, else 0
    for level = 0..max_depth-2 (i.e., L1->L2, L2->L3, L3->L4).
    """
    masks = []
    for level in range(max_depth - 1):
        parents = encoders[level]
        children = encoders[level + 1]
        mask = np.zeros((len(parents), len(children)), dtype=np.float32)

        for _, hierarchy in data:
            p = hierarchy[level]
            c = hierarchy[level + 1]
            if p in parents and c in children:
                mask[parents[p], children[c]] = 1.0

        masks.append(tf.constant(mask))
    return masks
```

#### 3.3.3 Sequential Model: Local Approach

The sequential model uses a different approach from the multi-head model. Prediction starts at the root: the model picks the top-level class, then uses that result to choose the next classifier, and so on. This continues until the maximum depth of four levels is reached or there is no classifier for the predicted parent. In those cases, the remaining levels are filled with `UNK`. This setup means each classifier handles only its own sub-problem, not the entire taxonomy. Each node classifier uses the identical architecture (`Input (224x224x3)` $\rightarrow$ `MobileNetV2 Frozen` $\rightarrow$ `Global Average Pooling 2D` $\rightarrow$ `Dense (512, relu)` $\rightarrow$ `Dropout (0.5)` $\rightarrow$ `Softmax Output`) arranged in a parent-to-child tree (Figure 14).

```python
# Figure 13. Implementation of the routing mechanism.
def predict_hierarchy_with_confidence(image_path):
    parent = "root"

    for level in range(MAX_DEPTH):
        node = load_node_model(level, parent)
        if node is None:
            pred_names.append("UNK")
            pred_indices.append(-1)
            confidences.append(0.0)
            parent = "UNK"
            continue
        model, idx_to_label = node
        probs = model.predict(img, verbose=0)[0]
        pred_idx = int(tf.argmax(probs).numpy())
        confidence = float(np.max(probs))
        label = idx_to_label.get(pred_idx, "UNK")
        pred_names.append(label)
        pred_indices.append(level_encoders[level].get(label, -1))
        confidences.append(confidence)
        if confidence < CONFIDENCE_THRESHOLD:
            remaining = MAX_DEPTH - level - 1
            pred_names.extend(["UNK"] * remaining)
            pred_indices.extend([-1] * remaining)
            confidences.extend([0.0] * remaining)
            break
        parent = label

    return pred_names, pred_indices, confidences
```

A confidence threshold (set to $0.2$) is used during prediction to enable non-mandatory leaf-node prediction (NMLNP). At each level, the model checks the highest SoftMax probability as a measure of confidence. If this confidence falls below the threshold, the process stops at that level and deeper nodes are set to `UNK`, preventing unreliable fine-grained predictions. While the confidence threshold mechanism is designed to limit error propagation by halting low-confidence predictions, empirical evaluation across different threshold values ($0.0, 0.2, 0.4$) showed minimal performance change, indicating that early stopping does not mitigate the model's structural weakness. The routing mechanism is shown in the code snippet in Figure 13.

### 3.4 Evaluation Framework

The evaluation framework is designed to directly address the limitations and research gaps identified in the literature review. All models are evaluated on the same held-out evaluation split (`EVAL`, $n = 5,478$), which is kept entirely separate from training and cross-validation data throughout the project.

#### 3.4.1 Standard Per-Level Metrics

Per-level flat precision, recall, and F1 are computed at each hierarchical level as a baseline reference, included primarily to allow comparison with prior work that reports flat metrics. These measures are acknowledged to be insufficient for hierarchical evaluation (as discussed in Section 2.7.1). The main evaluation, therefore, relies on the set- and distance-based measures outlined below.

#### 3.4.2 Set-Based Metrics

Hierarchical evaluation uses a set-based method based on [34]. Instead of looking at each level separately, this metric compares the full predicted taxonomic path and the true path as sets of labelled nodes and measures how much they overlap.

For each sample, both the predicted and true hierarchies are represented as sets of `(level, class)` pairs, leaving out `UNK` nodes. Hierarchical precision ($hP$) is the share of predicted nodes that are correct, and hierarchical recall ($hR$) is the share of true nodes that are found. The harmonic mean of these gives the hierarchical F1 score ($hF_1$):

$$hP = \frac{\sum_{i} |P_{i} \cap T_{i}|}{\sum_{i} |P_{i}|}, \quad hR = \frac{\sum_{i} |P_{i} \cap T_{i}|}{\sum_{i} |T_{i}|}, \quad hF_{1} = \frac{2 \cdot hP \cdot hR}{hP + hR}$$

A breakdown by depth is also calculated, grouping samples by how deep their true taxonomy goes, to see if performance drops as specificity increases. As noted in the literature review, set-based metrics can give inflated scores, so they are reported along with, not instead of, distance-based and confidence-weighted measures.

#### 3.4.3 Taxonomic Distance

Traditional accuracy-based metrics treat all errors equally, which is inappropriate in hierarchical classification, where misclassifications vary in severity. To capture this, taxonomic distance is introduced as a structure-aware metric.

Distance is computed using an edge-based formulation via the lowest common ancestor (LCA). Specifically, the distance between a predicted hierarchy $ph$ and the true hierarchy $th$ is defined as:

$$d(ph, th) = (d_{ph} - d_{lca}) + (d_{th} - d_{lca})$$

Where $d_{ph}$ and $d_{th}$ are the depths of the predicted and true nodes respectively, and $d_{lca}$ is the depth of their lowest common ancestor. `UNK` nodes are excluded when determining the LCA. A distance of zero indicates a perfect hierarchical match, while larger values correspond to increasingly severe misclassifications.

To address the dataset's imbalance, both micro-averaged (sample-weighted) and macro-averaged (class-balanced) distances are reported to provide complementary perspectives on model behaviour.

#### 3.4.4 Custom Hierarchical Confidence Metric (HCWD)

The metrics described above share a limitation identified as the confidence gap in the literature review. To address this limitation, a novel **Confidence-Weighted Hierarchical Distance (HCWD)** metric is introduced, addressing the core research question of how hierarchical evaluation can be redesigned to penalise confident taxonomic errors more than uncertain ones. Figure 15 illustrates the implementation of the HCWD metric.

```python
# Figure 15. Implementation of HCWD metric.
def calculate_custom_metric(predictions, true_labels, confidences,
                            predicted_hierarchies, true_hierarchies, alpha=0.5):
    n_samples = len(predictions)
    per_sample_scores = []
    per_level_scores = [[] for _ in range(MAX_DEPTH)]

    for i in range(n_samples):
        sample_score = 0.0
        taxonomic_distance = calculate_edge_counting_distance(
            predicted_hierarchies[i], true_hierarchies[i]
        )
        actual_depth = get_actual_depth(true_hierarchies[i])
        lca = find_lca_depth(predicted_hierarchies[i], true_hierarchies[i])
        level = max(get_actual_depth(true_hierarchies[i]), get_actual_depth(predicted_hierarchies[i]))

        confidence = confidences[i, get_actual_depth(predicted_hierarchies[i]) - 1]

        reward = (lca * confidence) / (1 + taxonomic_distance)
        penalty = alpha * confidence * taxonomic_distance
        level_contribution = reward - penalty
        sample_score += level_contribution
```

For each sample $i$, the score is defined as:

$$S_{i} = \frac{d_{lca} \cdot c_{i}}{1 + \delta_{i}} - \alpha \cdot c_{i} \cdot \delta_{i}$$

Where $d_{lca}$ represents the depth of the shared correct hierarchy, $c_{i}$ is the prediction confidence at the deepest predicted level, and $\delta_{i}$ is the taxonomic distance. The first term rewards the model for confidently predicting a path that shares deep structure with the ground truth; the second term penalises the model proportionally to both its confidence and the magnitude of its error, directly encoding the principle that an assertively wrong prediction should be penalised more than an uncertain one.

To analyse sensitivity, the metric is evaluated across multiple values of $\alpha \in \{0.1, 0.3, 0.5, 0.7, 1.0\}$, with $\alpha = 0.5$ used as the primary reporting setting.

The HCWD metric offers two advantages over existing measures:
1. Unlike standard accuracy, which treats any incorrect prediction as a complete failure, HCWD uses the lowest common ancestor to award partial credit for general correctness by rewarding the model for correctly identifying broader categories.
2. Unlike taxonomic distance and set-based metrics, which treat all predictions identically regardless of model certainty, HCWD scales both reward and penalty by the model's SoftMax confidence, meaning a confidently wrong prediction is penalised more heavily than an uncertain one making the same structural error. This makes the metric sensitive to both confidence and accuracy, which is particularly relevant in variable-depth taxonomies operating under an NMLNP setting.

#### 3.4.5 Inference Efficiency

Besides predictive performance, computational efficiency is measured for each model. Metrics include total inference time, average time per image, and model loading time. This is especially important for the sequential model, where inference can take longer depending on how deep the traversal goes, causing variable computational costs per sample.

---

## 4 Results and Discussion

Results are presented across five key dimensions: standard per-level accuracy, hierarchical set-based metrics, full-path accuracy, taxonomic distance analysis, and the proposed Confidence-Weighted Hierarchical Distance (HCWD) metric.

### 4.1 Standard Per-Level Accuracy

> **Figures 16, 17, and 18.** Standard per-level micro-averaged and macro-averaged Precision, Recall, and F1-score trends across Hierarchy Levels 1 to 4:
> * **Multi-Head Model (Figure 16):** Micro-averaged metrics remain near $\sim 0.97\text{--}0.98$ across Levels 1 and 2, drop to $\sim 0.66$ at Level 3, and fall to $\sim 0.19$ at Level 4. Macro-averaged metrics show precision staying slightly higher than recall/F1 from Level 2 ($\sim 0.96$ vs $\sim 0.90$) down to Level 4 ($\sim 0.27$ precision vs $\sim 0.17$ F1).
> * **Sequential Model (Figure 17):** Micro-averaged metrics start around $\sim 0.93$ at Level 1 and $\sim 0.92$ at Level 2, drop to $\sim 0.56$ at Level 3, and reach $\sim 0.18$ at Level 4. Macro-averaged metrics decline steadily from $\sim 0.94$ at Level 1 to $\sim 0.69$ at Level 2, $\sim 0.51$ at Level 3, and $\sim 0.14$ F1 at Level 4.
> * **Flat Model (Figure 18):** Micro-averaged metrics are highest at coarse levels ($\sim 0.99$ at Level 1, $\sim 0.98$ at Level 2), drop to $\sim 0.52$ at Level 3, and drop sharply to $\sim 0.10$ at Level 4. Macro-averaged metrics drop from $\sim 0.99$ at Level 1 to $\sim 0.85$ F1 at Level 2, $\sim 0.45$ F1 at Level 3, and $\sim 0.05$ F1 at Level 4.

Across all three models, macro-recall falls faster than macro-precision at deeper levels, revealing that all models learn to predict well-represented classes reliably while failing to retrieve rare taxa (a direct consequence of the long-tail distribution). The flat model performs marginally better than the sequential model and remains competitive at coarse levels. These flat metrics are reported for comparability with prior work only; as discussed in Section 2.7.1, they cannot capture taxonomic proximity or error severity, and the following sections address this through hierarchical measures.

### 4.2 Hierarchical Set-Based Metrics and Full-Path Accuracy

#### Figure 19: Set-Based Hierarchical Precision, Recall, and F1 Results

| Metric | Multi-Head V2 | Sequential | Flat |
| :--- | :--- | :--- | :--- |
| **Aggregate hierarchical metrics (micro-averaged, set-based)** | | | |
| Hierarchical Precision ($hP$) | **0.8060** | 0.7408 | 0.7553 |
| Hierarchical Recall ($hR$) | **0.8041** | 0.7433 | 0.7564 |
| Hierarchical F1 ($hF_1$) | **0.8050** | 0.7420 | 0.7559 |
| **Per-depth $hF_1$ breakdown** | | | |
| Depth 2 ($n = 45$) | **0.8482** | 0.4557 | 0.6103 |
| Depth 3 ($n = 3651$) | **0.8931** | 0.7915 | 0.8175 |
| Depth 4 ($n = 1782$) | 0.6688 | **0.6709** | 0.6632 |

*(Bold indicates the best value per row.)*

Results of set-based metrics are illustrated in Figure 19. Hierarchical precision ($hP$), recall ($hR$), and F1 ($hF_1$) evaluate the full predicted path as a set of level-tagged nodes, excluding `UNK`, rewarding partial correctness proportionally. The multi-head model achieves the highest $hF_1$ at $0.8050$, followed by the flat model ($hF_1: 0.7559$) and the sequential model ($hF_1: 0.7420$). The flat model's strong performance at Level 1 and Level 2 (observed in Section 4.1) is sufficient to produce a competitive aggregate $hF_1$. Moreover, the near symmetry of precision and recall for all three models indicates no systematic bias toward over- or under-specialisation error. It also highlights the limitation noted in Section 2.7.2 that set-based metrics cannot capture structural distance or over-specialisation errors.

The Depth 2 gap is the clearest indicator: multi-head ($0.8482$ $hF_1$) versus sequential ($0.4557$ $hF_1$), a difference of about $0.40$. When the taxonomy is shallow, the sequential model's top-level classifier gets little focused training, while the multi-head model learns all levels together. At Depth 4, the gap narrows, and the sequential model slightly leads ($0.6709$ vs $0.6688$). Each node-level classifier in the cascade trains only on its local sub-problem, giving a small advantage at full depth. This does not change the overall result, but it identifies a genuine trade-off that practitioners requiring fine-level accuracy at maximum depth should consider.

As noted in Section 2.7.2, set-based metrics can appear inflated through credit for correctly predicted coarse nodes; they are therefore reported alongside the distance-based measures below.

**Full-Path Accuracy (FPA)** is defined here as the proportion of samples for which the predicted hierarchy exactly matches the true hierarchy at every level up to the sample's true depth (`UNK`-padded levels excluded), equivalent to the proportion achieving a taxonomic distance of zero. The multi-head model leads at **52.96%** (2,901 samples), followed by the sequential model at **44.69%** (2,448) and the flat model at **36.29%** (1,988). The flat model's FPA of 36.29%, achieved without any hierarchical training objective, demonstrates that bottom-up probability aggregation is a viable evaluation-time strategy, though not a substitute for genuine hierarchical learning. The sequential model's 44.69% largely reflects its architectural guarantee of path consistency: a predicted child is, by tree traversal, always a descendant of the predicted parent.

### 4.3 Taxonomic Distance and Error Type Analysis

#### Figure 20: Taxonomic Distance Metrics Across Model Architectures

| Metric | Multi-Head V2 | Sequential | Flat |
| :--- | :--- | :--- | :--- |
| Micro taxonomic distance (sample-weighted) | **$1.3996 \pm 1.7035$** | $1.7141 \pm 1.8565$ | $1.6274 \pm 1.4512$ |
| Macro taxonomic distance (class-weighted) | **1.8886** | 2.0942 | 2.0152 |
| Perfect matches ($\text{distance} = 0$) | **2,901 (52.96%)** | 2,448 (44.69%) | 1,988 (36.29%) |

*(Bold indicates the best value per row.)*

Micro taxonomic distance (Figure 20) confirms the multi-head model as the most accurate hierarchically, with a mean distance of $1.3996$ ($\pm 1.7035$), compared to the flat model ($1.6274 \pm 1.4512$) and sequential model ($1.7141 \pm 1.8565$). The sequential model's substantially higher standard deviation reflects error propagation, its principal limitation. The flat model, despite its simpler architecture, produces more consistent errors of moderate severity. A consistent micro-macro gap is observed across all three models, confirming that error severity is systematically higher for less-represented species in all cases. Notably, the multi-head model exhibits the largest micro-macro gap ($0.49$) despite its superior overall performance, suggesting that while it handles the dataset as a whole most effectively, its relative disadvantage on rare classes is proportionally greater than that of the other two models.

#### Figures 21, 22, and 23: Taxonomic Distance (Edge Count) Distributions ($n = 5,478$ samples)

| Edge Distance | Multi-Head V2 (Fig. 21) | Sequential (Fig. 22) | Flat (Fig. 23) |
| :--- | :--- | :--- | :--- |
| **0 (Exact Match)** | 2,901 (53.0%) | 2,448 (44.7%) | 1,988 (36.3%) |
| **1** | 10 (0.2%) | 0 (0.0%) | 0 (0.0%) |
| **2 (Sibling Error)** | 1,450 (26.5%) | 1,724 (31.5%) | 2,579 (47.1%) |
| **3** | 19 (0.3%) | 0 (0.0%) | 4 (0.1%) |
| **4 (Cross-Branch)** | 943 (17.2%) | 946 (17.3%) | 849 (15.5%) |
| **5** | 2 (0.0%) | 5 (0.1%) | 4 (0.1%) |
| **6 (Severe Error)** | 153 (2.8%) | 352 (6.4%) | 49 (0.9%) |
| **7 (Severe Error)** | 0 (0.0%) | 3 (0.1%) | 5 (0.1%) |

The taxonomic distance distributions (Figures 21, 22, 23) provide a structured characterisation of error severity across the three models, mapping onto the error types defined in Section 2.6:

* **Distance-2 Predictions (Sibling Errors):** Representing typical sibling errors where the model correctly identifies the parent category but confuses classes one level below, these are a dominant failure across all models: sequential ($31.5\%$), multi-head ($26.5\%$), and flat ($47.1\%$). The frequency of this error type decreases with greater hierarchical awareness, suggesting that explicit hierarchical training reduces within-subtree confusion.
* **Distance-4 Predictions (Cross-Branch Errors):** Corresponding to more severe cross-branch errors, these are comparable across models (sequential: $17.3\%$, multi-head: $17.2\%$, flat: $15.5\%$), indicating this failure mode is not strongly affected by modelling strategy.
* **Distance $\ge 6$ Predictions (Severe Errors):** The most meaningful differentiator between models is the rate of severe errors at distance 6 or above. The sequential model exhibits the highest rate at $6.5\%$, compared to $2.8\%$ for the multi-head model and approximately $1.0\%$ for the flat model. This is a direct consequence of error propagation: when the sequential model's Level 1 classifier fails, the traversal is committed to an entirely wrong subtree. The multi-head model's substantially lower severe-error rate ($2.8\%$) despite a comparable distance-4 rate suggests that its errors, when they occur, tend to be local and recoverable rather than globally catastrophic.
* **Distance-1 and Distance-3 Predictions:** The multi-head model (Figure 21) also shows a noticeable concentration of errors at distances 1 ($0.2\%$) and 3 ($0.3\%$), indicating a mixture of under-specialisation and over-specialisation. Distance-1 errors reflect predictions that stop one level too early, while distance-3 errors correspond to predictions that overshoot into neighbouring subtrees.

This error characterisation has direct implications for model selection. If the primary concern in a deployment context is avoiding catastrophic errors, all three models perform comparably well, with relatively few predictions falling into this category. If the concern is fine-grained accuracy and minimising sibling errors, the multi-head model offers the clearest advantage, as evidenced by its lower mean distance and higher FPA.

### 4.4 Confidence-Weighted Hierarchical Distance

> **Figure 24.** HCWD Metric Performance Across Penalty Weights ($\alpha = 0.1 - 1.0$) for All Models ($n = 5,478$ images). Multi-Head V2 consistently leads across all $\alpha$ values, Sequential remains moderately positive, and Flat crosses below zero as $\alpha$ approaches $1.0$.

When $\alpha$ is set to $0.1$, the ranking matches the $hF_1$ results: multi-head ($0.8471$) comes first, followed by sequential ($0.6574$), and then flat ($0.6398$). At the primary reporting setting of $\alpha = 0.5$, multi-head achieves $0.675$, sequential achieves $0.448$, and flat achieves $0.321$. As $\alpha$ increases, the models exhibit differences that earlier metrics did not capture.

The flat model's negative HCWD score at $\alpha = 1.0$ ($-0.0777$) represents the most significant result in this evaluation. A negative score indicates that confident errors are so taxonomically severe that they outweigh the reward from correct predictions. This outcome directly results from training without hierarchical constraints: cross-entropy loss does not provide a signal that rewards taxonomic proximity, leading the model to assign high confidence to species patterns regardless of their taxonomic position. In contrast, the multi-head and sequential models maintain positive scores at $\alpha = 1.0$ ($0.4591$ and $0.1856$, respectively) because hierarchical training, either through penalty loss or tree traversal, shapes predictions so that errors tend to be taxonomically local. Their confident predictions remain structurally accurate, even when incorrect at the leaf level.

This result supports the metric's purpose and helps address the confidence gap discussed in Section 2.8. Without HCWD, the flat model seems like a reasonable option: it performs well on flat metrics, is not much worse on $hF_1$ or taxonomic distance, and has a low rate of distance $\ge 6$ errors. However, with HCWD, the flat model is shown to be especially vulnerable to the most serious type of failure in taxonomic classification. As $\alpha$ increases, the standard deviation grows, indicating that the metric is working as intended by making it easier to distinguish between models that make cautious mistakes and those that make confident mistakes.

### 4.5 Inference Efficiency

The multi-head model is the most computationally efficient, at $23.26\text{ ms}$ per image (load: $1.537\text{ s}$), and performs a single forward pass regardless of taxonomic depth. The flat model requires $56.30\text{ ms}$ per image (load: $1.841\text{ s}$), $2.4\times$ slower despite performing no hierarchical computation during inference; the overhead arises from post-hoc probability aggregation across all levels. The sequential model is substantially slower at $504.65\text{ ms}$ per image (load: $19.188\text{ s}$ for all node models), approximately $21.7\times$ slower than the multi-head model. Its inference cost also varies with predicted depth, introducing unpredictable latency that would be problematic in high-throughput deployments. While these differences do not affect classification quality in this static evaluation, they are a material consideration for practical adoption and are summarised in Figure 25.

#### Figure 25: Inference Efficiency Comparison Across Model Architectures

| Metric | Multi-Head V2 | Sequential | Flat |
| :--- | :--- | :--- | :--- |
| Model load time (s) | **1.537** | 19.188 | 1.841 |
| Total inference time (s) | **127.432** | 2764.476 | 308.427 |
| Per-image inference time (ms) | **23.26** | 504.65 | 56.30 |
| Speedup vs Sequential | **21.7x** | 1.0x (baseline) | 9.0x |

### 4.6 Overall Discussion

#### Figure 26: Overall Comparative Performance of Models Across Evaluation Metrics

| Category / Metric | Model 1: Multi-Head V2 (Best) | Model 2: Sequential (2nd) | Model 3: Flat (3rd) |
| :--- | :--- | :--- | :--- |
| **Hierarchical Set Metrics** | | | |
| $hF_1$ | **0.8050** | 0.7420 | 0.7559 |
| $h\text{Precision}$ | **0.8060** | 0.7408 | 0.7553 |
| $h\text{Recall}$ | **0.8041** | 0.7433 | 0.7564 |
| **Taxonomic Distance** | | | |
| Exact match ($\text{dist} = 0$) | **53.0%** | 44.7% | 36.3% |
| Macro taxonomic distance | **1.889** | 2.094 | 2.015 |
| **Custom Metric (HCWD)** | | | |
| Score ($\alpha = 0.5$) | **0.675** | 0.448 | 0.321 |

Across all hierarchical metrics (Figure 26), the multi-head model consistently outperforms the other two: highest $hF_1$ ($0.8050$), highest FPA ($52.96\%$), lowest macro taxonomic distance ($1.889$), lowest catastrophic error rate ($3.7\%$), and highest HCWD at every $\alpha$. This supports the hypothesis that global hierarchical learning, optimising shared representations across all levels simultaneously with an explicit consistency penalty, is better suited to this variable-depth dataset than either local sequential or flat aggregation.

The sequential model's results are best understood as a high-variance trade-off: competitive when its top-level classifiers are correct, but prone to severe cascading errors when they are not, as evidenced by its $6.5\%$ severe error rate.

The flat model's results illustrate precisely the concern raised in the literature review: under flat per-level metrics and set-based metrics, the flat model appears competitive at coarse levels, yet under HCWD at $\alpha = 1.0$, it is the only model to score negative, exposing confident taxonomically distant predictions that flat measures cannot detect.

A finding common to all three models is the substantial Level 3-to-Level 4 accuracy drop, and the persistent micro-macro distance gap; fine-grained classification on a long-tail, variable-depth taxonomy remains the core unsolved challenge, independent of modelling strategy. No model comes close to solving it: even the best-performing multi-head model achieves a Level 4 accuracy of only $0.1886$ and an $hF_1$ of $0.6688$ for depth-4 samples. These limitations are not unexpected given the constraints of the experimental setup, but they motivate the future work directions discussed in the Conclusion.

---

## 5 Conclusion

### 5.1 Summary

This dissertation investigated which of two hierarchical modelling strategies, a global multi-head approach or a local sequential approach, produces measurably better outcomes in hierarchical image classification, and how those outcomes should be evaluated. A flat classifier was used as a baseline to align with standard practice and highlight the limits of flat metrics in hierarchical tasks. Three models were implemented under a controlled experimental setup sharing a MobileNetV2 backbone: a flat species classifier, a multi-head global hierarchical model with a consistency penalty loss, and a sequential tree-based model using top-down local classification per parent node. All were evaluated on a custom dataset of approximately 42,000 images spanning 265 species across a four-level variable-depth taxonomy with real-world class imbalance. A five-measure evaluation framework, comprising per-level accuracy, hierarchical precision/recall/F1, depth-aware full-path accuracy, taxonomic distance with error type characterisation, and the proposed Confidence-Weighted Hierarchical Distance (HCWD) metric, was applied uniformly across all models. The multi-head model outperformed both alternatives on every hierarchical measure and inference efficiency. The sequential model showed a high-variance error pattern, reflecting the effects of error propagation. The flat baseline confirmed that standard flat metrics give a misleading impression of hierarchical competence, demonstrating the necessity of the evaluation framework developed in this project.

### 5.2 Critical Evaluation of Achievements

All three objectives defined in Section 1.2 were met. The fair empirical comparison of three representative hierarchical modelling strategies, conducted under identical experimental conditions, is itself a contribution to the limited literature on this topic. The evaluation framework advances standard practice in two ways: the HCWD metric scales error penalties by model confidence to address the gap noted in prior work, and the structured error-type analysis using LCA distributions offers a clearer breakdown of failure modes rarely reported in comparative studies. The finding that the multi-head model outperforms the sequential model on all hierarchical measures, including the catastrophic error rate, provides empirical evidence against the assumption that the sequential model's explicit tree traversal guarantees hierarchical quality. The sequential model's high FPA ($44.69\%$) occurs alongside a high catastrophic-error rate due to error propagation: strong performance when top-level predictions are correct, and severe failure when they are not. This pattern would be invisible under standard metrics alone.

Compared to published benchmarks on datasets such as iNaturalist or ImageNet (with hierarchy), the Level 4 accuracy figures reported here (below $0.19$ for all models) are low. Direct comparison is complicated by significantly different dataset characteristics and the absence of backbone fine-tuning, which is the most likely cause of the poor overall performance. The decision to freeze the backbone, while methodologically sound for isolating the effect of hierarchical modelling strategy, inevitably constrains the maximum performance achievable. The HCWD metric requires validation on further datasets and comparison with alternative confidence-aware measures before its generality can be claimed; the results presented here are a proof of concept rather than a definitive benchmark.

### 5.3 Limitations and Future Work

Several limitations constrain the scope of the conclusions:

* **Frozen Backbone:** The most significant limitation is the frozen backbone. While methodologically justified for isolating the effect of hierarchical modelling strategy, it constrains absolute performance and likely contributes to the sharp accuracy drop at Level 4. Future work should fine-tune the backbone, or adopt a larger architecture such as EfficientNet-B4 [33], and re-run the full evaluation to establish an upper bound on achievable performance.
* **Sequential Model Latency:** The sequential model's inference cost of $504\text{ ms}$ per image (approximately $22\times$ slower than the multi-head model) makes it impractical for high-throughput deployment; investigating whether the confidence-threshold early stopping mechanism provides a favourable latency-accuracy trade-off is a direct next step.
* **Residual Path Consistency (TICE):** A formal hierarchical consistency measure (TICE) was not computed for the multi-head model; implementing this would quantify the residual effect of the penalty loss and establish whether any path inconsistencies remain after training.
* **Granular Error-Type Classification:** The error-type breakdown was based on LCA distributions. A more detailed, per-sample classification using the taxonomy definitions from Chapter 2 would improve this analysis and can be easily implemented given the existing distance and LCA pipeline.
* **Open-Set Generalisation:** A future project could also investigate open-set generalisation by holding out species at test time, which was a planned objective deprioritised due to time constraints.

### 5.4 Critical Reflection on Project

The project was well-managed given its constraints. Choosing a shared backbone and unified dataset from the start ensured clean architectural comparisons and interpretable results. Retaining the dataset's natural class imbalance and variable depth, rather than curating a balanced subset, increased evaluation complexity but yielded results that better reflect real-world conditions and provided deeper analytical insights. The custom evaluation framework was the most time-consuming aspect, but also the most valuable. Without it, the flat model's apparent strength at higher levels would have masked its inability to use taxonomic structure, and the sequential model's catastrophic error rate would have gone unnoticed. The main shortcoming was not implementing TICE and backbone fine-tuning experiments within the project timeline. Both were recognised as important but were deprioritised due to time constraints. Future work should prioritise these experiments over additional metric development, as they would most directly strengthen the empirical conclusions. Modular evaluation scripts, version-controlled models, and a reproducible data pipeline ensured consistent results and made the evaluation framework easy to extend.

---

## References

1. Bertinetto, Luca, et al. "Making better mistakes: Leveraging class hierarchies with deep networks." *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2020. Link: <https://arxiv.org/abs/1912.09393v2>
2. Sani, Depanshu, and Saket Anand. "Learning and Evaluating Hierarchical Feature Representations." *arXiv:2503.07853*, 2025. Link: <https://arxiv.org/abs/2503.07853v2>
3. Kosmopoulos, Aris, et al. "Evaluation measures for hierarchical classification: a unified view and novel approaches." *Data Mining and Knowledge Discovery* 29.3 (2015): 820–865. Link: <https://arxiv.org/abs/1306.6802>
4. Silla Jr, Carlos N., and Alex A. Freitas. "A survey of hierarchical classification across different application domains." *Data Mining and Knowledge Discovery* 22.1 (2011): 31–72. Link: <https://link.springer.com/article/10.1007/S10618-010-0175-9>
5. Asadi, Mehrdad, et al. "Clinically-Inspired Hierarchical Multi-Label Classification of Chest X-rays with a Penalty-Based Loss Function." *arXiv preprint arXiv:2502.03591*, 2025. Link: <https://arxiv.org/abs/2502.03591>
6. Gomez-Donoso, Francisco, et al. "Accurate Multilevel Classification for Wildlife Images." *Computational Intelligence and Neuroscience* vol. 2021, 6690590, 1 Apr. 2021. Link: <https://onlinelibrary.wiley.com/doi/10.1155/2021/6690590>
7. Mohanty, Sharada P., et al. "Using Deep Learning for Image-Based Plant Disease Detection." *Frontiers in Plant Science* vol. 7, 1419, 2016. Link: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5032846/>
8. Rezende, Pâmela M., et al. "Evaluating hierarchical machine learning approaches to classify biological databases." *Briefings in Bioinformatics* vol. 23, 4, 2022. Link: <https://pmc.ncbi.nlm.nih.gov/articles/PMC9310517/>
9. Zhu, Xinqi, and Michael Bain. "B-CNN: Branch Convolutional Neural Network for Hierarchical Classification." *arXiv:1709.09890*, 2017. Link: <https://arxiv.org/pdf/1709.09890>
10. Chen, Chao, et al. "A review of convolutional neural network based methods for medical image classification." *Computers in Biology and Medicine* vol. 185, 2025. Link: <https://pubmed.ncbi.nlm.nih.gov/39631108/>
11. Dilek, Esma, and Murat Dener. "Computer Vision Applications in Intelligent Transportation Systems: A Survey." *Sensors* 23, no. 6: 2938, 2023. Link: <https://doi.org/10.3390/s23062938>
12. Saini, A., Gill, N. S., Gulia, P., Singh, K., and Moreira, F. "A hierarchical multi-class classification system for face and text datasets." *Frontiers in Computer Science*, 2025. Link: <https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2025.1550453/full>
13. Park, Seulki, Youren Zhang, Stella X. Yu, Sara Beery, and Jonathan Huang. "Visually consistent hierarchical image classification." *arXiv:2406.11608*, 2024. Link: <https://arxiv.org/abs/2406.11608>
14. Hoang, V.-N., T.-L. Le, H.-Q. Nguyen, T. T.-N. Nguyen, and V.-S. Hoang. "An adaptive hierarchical loss for taxonomic labels and its application for plant identification." *2023 International Conference on Multimedia Analysis and Pattern Recognition*. Link: <https://ieeexplore.ieee.org/document/10288847>
15. Yan, Zhicheng, et al. "HD-CNN: hierarchical deep convolutional neural networks for large scale visual recognition." *Proceedings of the IEEE International Conference on Computer Vision*, 2015. Link: <https://arxiv.org/abs/1410.0736>
16. He, Long, and Dandan Song. "Hierarchical image classification with a literally toy dataset." *International Conference on Mechanisms and Robotics (ICMAR 2022)*, Vol. 12331, SPIE, 2022. Link: <https://arxiv.org/abs/2111.00892>
17. Heon, Jae. "FedTH: Tree-based Hierarchical Image Classification in Federated Learning." 2022. Link: <https://openreview.net/pdf?id=BHcLLPzHOxA>
18. Wehrmann, J., Cerri, R., & Barros, R. "Hierarchical Multi-Label Classification Networks." *ICML*, 2018. Link: <https://proceedings.mlr.press/v80/wehrmann18a.html>
19. Senoussi, Malek, Thierry Artières, and Paul Villoutreix. "Hierarchical novel class discovery for single-cell transcriptomic profiles." 2024. Link: <https://arxiv.org/abs/2409.05937>
20. Wang, Rui, Cong Zou, Weizhong Zhang, Zixuan Zhu, and Lihua Jing. "Consistency-aware Feature Learning for Hierarchical Fine-grained Visual Classification." *Proceedings of the 31st ACM International Conference on Multimedia*, 2023. Link: <https://doi.org/10.1145/3581783.3612234>
21. Costa, Eduardo P., Ana C. Lorena, André C. P. L. F. Carvalho, and Alex A. Freitas. "A review of performance evaluation measures for hierarchical classifiers." *AAAI Workshop*, 2007. Link: <https://www.cs.kent.ac.uk/people/staff/aaf/pub_papers.dir/AAAI-Wksp-2007-Costa.pdf>
22. Cerri, Ricardo, Gisele L. Pappa, André Carlos P. L. F. Carvalho, and Alex A. Freitas. "An Extensive Evaluation of Decision Tree-Based Hierarchical Multilabel Classification Methods and Performance Measures." *Computational Intelligence* 31, 1 (February 2015): 1–46. Link: <https://doi.org/10.1111/coin.12011>
23. Vaswani, Ashwin, et al. "All mistakes are not equal: Comprehensive hierarchy aware multilabel predictions (champ)." *Proc. Int. Conf. Pattern Recognit.*, Springer Nature Switzerland, 2024. Link: <https://arxiv.org/abs/2206.08653>
24. Drange, G. "Arthropod Taxonomy Orders Object Detection Dataset." *Kaggle*, 2018. Link: <https://www.kaggle.com/datasets/mistag/arthropod-taxonomy-orders-object-detection-dataset>
25. Kaggle Dataset. "Hierarchical Multi-Domain Image Dataset."
26. Deng, J., W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei. "ImageNet: A Large-Scale Hierarchical Image Database." *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2009, pp. 248–255.
27. Krizhevsky, A. "Learning Multiple Layers of Features from Tiny Images." *Tech. Rep.*, Univ. of Toronto, 2009. Link: <https://www.cs.toronto.edu/~kriz/cifar.html>
28. Santurkar, S., D. Tsipras, and A. Madry. "BREEDS: Benchmarks for Subpopulation Shift." *arXiv:2008.04859*, 2020.
29. Van Horn, G., et al. "The iNaturalist Species Classification and Detection Dataset." *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018.
30. Wah, C., S. Branson, P. Welinder, P. Perona, and S. Belongie. "The Caltech-UCSD Birds-200-2011 Dataset." *Tech. Rep. CNS-TR-2011-001*, California Inst. of Tech., Pasadena, CA, 2011. Link: <https://data.caltech.edu/records/20098>
31. Johnson, Alistair, Tom Pollard, Roger Mark, Seth Berkowitz, and Steven Horng. "MIMIC-CXR Database" (version 2.1.0). *PhysioNet*, 2024. RRID:SCR_007345. Link: <https://doi.org/10.13026/4jqj-jw95>
32. Kaggle. "Stanford Cars Dataset by classes folder."
33. Tan, M., and Q. V. Le. "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks." *Proc. 36th Int. Conf. Mach. Learn. (ICML)*, 2019. Link: <https://arxiv.org/abs/1905.11946>
34. Kiritchenko, S., S. Matwin, R. Nock, and A. F. Famili. "Learning and Evaluation in the Presence of Class Hierarchies: Application to Text Categorization." 2006. Link: <https://link.springer.com/chapter/10.1007/11766247_34>
