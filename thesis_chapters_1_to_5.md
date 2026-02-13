

<!-- Page 1 -->


Formal Verification of Deep Learning Models for Safety and Reliability

## Abuhuraira, Mahadi

241230015
B.Sc. (A.B.U Zaria, 2023)
An MSc/PhD PROPOSAL SUBMITTED TO THE

## Department Of Computer Science, Faculty Of Computing,


## Nile University Of Nigeria,


## In Partial Fulfillment Of The Requirements For The Award Of The Degree Of Master

OF SCIENCE (M.Sc.)

## February, 2026



<!-- Page 2 -->



<!-- Page 3 -->


## Abstract

The growing adoption of deep learning systems within safety-critical systems, such as
autonomous vehicle systems, medical imaging systems, and industrial control systems, has
heightened interest in the dependability of these so-called opaque systems. Traditional evaluation
measures, including testset accuracy, model the average-case behaviour but are by nature
inadequate to identify worst-case behaviour, which encourages a dangerous illusion of safety
between apparent model performance and its true operational safety. This dissertation challenges
the effectiveness of formal verification methods as one way of bridging this gap. It outlines an
end-to-end verification pipeline that converts a standard PyTorch based neural network to the
Open Neural Network Exchange (ONNX) format, and thus allows strict mathematical
verification using the Marabou Satisfiability Modulo Theories (SMT) solver. Using the MNIST
data repository as a realistic benchmark on visual perception tasks, a neural network of safety-
critical was trained to reach a classification accuracy of more than 96 per cent. The results of the
experiment demonstrate the significant difference between the traditional measures of accuracy
and official safety estimates. As the model rightly categorized the inputs when the test was
conducted under regular test conditions, the formal verifier found a violation rate of 20.00 per
cent, thus confirming the presence of covert adversarial vulnerability that cannot be identified
using purely statistic testing. This thesis measures the above mentioned difference as a
“Robustness Drop” and provides a visual depiction of the deterministic decision-boundary
failures that cause safety breaches. Based on these findings, the dissertation suggests making it
mandatory to use formal safety certificates in high-risk AI implementations and create standard
and open verification procedures that prove safety assertions by mathematical proof, not
statistical inference.
Keywords: Deep Learning Safety, Formal Verification, Adversarial Robustness, Marabou SMT
Solver, ONNX, Reality Gap, Trustworthy AI.


<!-- Page 4 -->


# CHAPTER ONE


## Introduction


### 1.1 Background of the Study

The aggressive growth of the Artificial Intelligence (AI) and, especially, Deep Learning (DL),
has radically changed the technological environment, allowing unparalleled possibilities in all
areas, which include medical diagnostics, financial prediction, autonomous transportation, and
air mobility in cities. An example of this improvement is Deep Neural Networks (DNNs) which
have been shown to exhibit an extraordinary ability to approximate highly nonlinear functions, as
well as to acquire high-dimensional patterns on large data sets, frequently rivalling human
performance in particular classification and regression problems. However, this success in
operation inevitably comes with significant levels of opaqueness; the logic of the decision
making processes used within the DL models are mostly black boxes in the sense that, a human
operator and a human regulator cannot comprehend the inner working of the model. Lack of
interpretability, and more importantly, no formal guarantees on the behaviour of such models
under adversarial or novel conditions are some of the critical limitations to their application in
safety-critical situations, as Huang et al. (2020) note, the empirical effectiveness of these models
is undeniable. The stochastic nature of the training process and the extreme sensitivity of neural
networks to small changes in the input, also known as adversarial examples, are an existential
threat in case such systems are tasked to make life and safety decisions on behalf of humanity. As
a result, there has been a paradigm shift in the field of assuming a higher predictive accuracy to a
strict guarantee of safety and reliability, thus preconditioning the entry of formal techniques
(Zhang and Li, 2020).
Formal verification is the mathematically rigid counterpart of the traditional software testing.
Unlike empirical methods of testing and validation, like cross-validation or statistical analysis,
which can only prove the existence of errors, but never their complete absence, formal
verification aims at giving a mathematical signal that a system meets a given property
(specification) on all possible inputs in a given domain. In the case of DL, it means showing that


<!-- Page 5 -->

the output of a particular neural network is always within a safe region under specified
conditions of allowable input perturbations (commonly represented as an L
infinity norm ball) (Srivastava, 2023). This statistical confidence to provable certainty is non-
trivial; neural networks have been known to be an NP-complete to verify, because the activation
functions (such as The Rectified Linear Unit (ReLU)) are not convex. Although computationally
infeasible, the pressure toward such rigour has been driven by the recent regulatory demands,
and the introduction of standards to require explainable and verifiable AI, especially in the
automotive and aerospace industries where failure is not an option (Guidotti, 2023).
This has been a fast field with an initial starting point of validation of the simple networks in
feed-forward, and sophisticated networks in object detection and reinforcements. The original
techniques concentrated the most on local resistance- making sure that a classification is
unaltered even in the presence of trivial noise. In modern research, such as Elboher et al. (2024)
have broadened the scope to focus on the verification of object detection models, which are a
considerably more difficult terrain to navigate with the combined demands of classification and
localization (regression). Additionally, the integration of Deep Reinforcement Learning (DRL)
into robotic control systems has required the need to develop new frameworks that make it
possible to cheque temporal-logic properties with respect to sequential decision-making
processes, thereby ensuring that the agent adheres to safety requirements when generating a
trajectory (Corsi et al., 2021; Schmidt, 2024). This scope of work highlights the idea that formal
verification is no longer a theoretical backwater but an important part of the Trustworthy AI
ecosystem, which is needed to fill the quality gap between experimental algorithms and certified
and deployable systems.
Nevertheless, formal methods of machine learning present their own distinct challenges and
make it a challenge in comparison to traditional software verification. Verification in the
traditional software is done against a well-defined specification based on source code and design
documents. By comparison, machine-learning models write their own logic in the training
process which can contain millions of parameters that are inaccessible to manual inspection. This
phenomenon creates what Larsen et al. (2022) introduce as a so-called specification problem,


<!-- Page 6 -->

that is, it is as hard to define what is meant by the correctness of a network as the verification
process itself. The recent literature has also focused on the fact that a model can be
mathematically validated in the training distribution but not work in the real world when there
are distributional shifts or other modelling errors (Dickson, 2024; Viot et al., 2022). This research
is therefore at the interplay between these two issues, where it is hoped to carry out, apply and
test a formal verification system that would deal with these complications thus assisting in the
creation of safer and more trustworthy deep-learning systems.

### 1.2 Statement of the Problem

The essence of the problem that this study centres on is the inherent inefficiency of conventional
validation methods to ensure that DL models are safe in high-stakes settings. Although state-of-
the-art accuracy can be found on benchmark data sets with DL models like Convolutional Neural
Networks (CNNs) they are fragile in nature, and prone to a set of attacks known as adversarial
attacks, imperceptible perturbations in input data that can lead to disastrous misclassifications. In
safety-related areas, such as self-driving and medical imaging, one mistake can cost a life or a
possible economic catastrophe. The customary approach to software testing of finite sets of test
cases is mathematically unable to reach the infinite input space of high-dimensional neural
networks (Maity, 2024). Therefore a known precision of 99% on a test set is not a guarantee
about the behaviour of the model on the other 1% of the edge cases which in practise tend to
represent the most dangerous modes of failure. The fact that these so-called black-box models
are obfuscated also makes the situation complicated because developers could not easily track a
failure back to a particular line of code or logic error, which makes the traditional debugging
useless (Huang et al., 2020; Zhang and Li, 2020). This unprovable safety is a hindrance to the
regulatory acceptance and acceptance of autonomous systems in the eyes of the people.
The main approach to this dilemma has been the creation of specialised solvers, like Reluplex,
Marabou and ERAN that attempt to cheque such properties as local robustness and monotonicity.
However, the existing literature presents a strong scale of dichotomy of completeness and
scalability. Complete validation algorithms, such as those based on Satisfiability Modulo
Theories (SMT) or Mixed-Integer Linear Programming (MILP) are guaranteed to be free of


<!-- Page 7 -->

errors; but large, modern networks with millions of parameters are in computing practise
intractable (Krichen, 2023; Namiot et al., 2022). On the other hand, more scalable methods such
as abstract interpretation or interval bound propagation exhibit superior scaled results, but often
provide very loose bound results, which leads to false positives, i.e. purported safe models are
falsely labelled unsafe. Additionally, it has been found that there is a so-called Reality Gap
(Dickson, 2024; Viot et al., 2022) and an Implementation Gap (Zhang, n.d.); both gaps emerge
due to the fact that formal proof is only applicable to an abstract model of reality, rather than to
the real code compiled or to the real environment. The vast majority of existing structures are
offline and do not consider any runtime errors or bugs in the underlying deep-learn libraries (e.g.,
TensorFlow or PyTorch), and thus a critical vulnerability of the verification pipeline (Raju,
2025).
This study assesses a severe void that is typified by the lack of a cohesive and practical system
that takes formal checking tools and also critically reviews the effectiveness of such tools based
on safety-centric measures that go beyond mere precision. Although the literature abounds with
new solver algorithms, the comparative studies that explicitly analyse the Violation Rate (Corsi
et al., 2021) of these models under a variety of safety specifications, i.e. safety, robustness and
monotonicity, and at the same time acknowledge the limitations of offline verification seem to be
low. Recent research is inclined to separate the validation of the model and the reliability of its
realisation, thus overlooking the so-called implementation gap as proposed by Zhang (n.d.). In
turn, the proposed study suggests developing and testing a formal verification system, which
makes use of modern software (e.g. Marabou and ProVe) to identify unsafe behaviours in deep
neural networks. This study will provide a more holistic approach to assurance by focusing on
the mathematical demonstration of safety properties in addition to the practical limitations of
such demonstrations in practical situations.

### 1.3 Research Question(s) / Hypotheses.

To overcome the discovered issue and fill the gaps in the existing literature, the proposed study
will be informed by the following research questions:


<!-- Page 8 -->


- **a) What are the methods of mathematically defining and encoding formal safety and**

reliability specifications, that is, robustness and monotonicity, into deep-learning models
used in safety-critical classification tasks?

- **b) How well can the current tools of formal verification (e.g., Marabou, ERAN or ProVe)**

identify an adversarial vulnerability and ensure safety of convolutional neural networks
(CNNs) that are trained on a standard dataset?

- **c) How do methods of exact verification and approximation methods trade off with the**

depth and complexity of networks and what are the computational trade-offs in terms of
their application to safety-critical networks? What are the implications of these trade-offs
on the Violation Rate?

### 1.4 Aim and Objectives of the Study.

The main objective of the study is to design, deploy, and test a structured formal verification
system that will axiomatically ensure the security and stability of deep-learning models and
hence reduce the risks that the latter presents when applied in a black-box manner.
The targeted goals by which this goal would be met are:

- **a) To specify and formalise clear safety properties, such as local robustness to the**

perturbations of the norm of the product of length L infinity and monotonicity of
properties, of target deep-learning models.

- **b) To apply a prototype verification pipeline by incorporating the state of the art open-**

source verification tools (namely referring to solver, e.g. Marabou, ERAN, or ProVe) into
the analysis of both feedforward and convolutional neural networks.

- **c) To analyse the framework effectiveness in terms of the Violation Rate and computational**

performance (scalability) on a standard dataset (MNIST and GTSRB), a comparison of
the results with standard empirical testing procedures will be made to show the greater
confidence that formal methods give.


<!-- Page 9 -->


### 1.5 Significance / Motivation of the Study.

This study is driven by the fact that it is an urgent effort to certify artificial intelligence systems,
before they can be adopted into the web of everyday life. The new Urban Air Mobility (UAM)
industry, which consists of drones and air taxis and is identified by Davidoff et al. (2024), needs
a degree of safety assurance that is several hundredfold greater than the existing statistical
validation techniques. Research conducted by this study is important because it would offer some
sort of a safety net to such technologies. This study has a direct impact on reducing the risk of
accidents and the legal responsibility of manufacturers by providing a structure that would allow
demonstrating mathematically that such a network cannot make the mistake of identifying a stop
sign as a speed-limit sign (which is one of the most frequent failure modes in autonomous
driving). This does not only simply represent a technical enhancement, but a precondition to the
ethical use of AI; without it, the trust that it takes to roll out the autonomous systems on a large
scale cannot be achieved (Larsen et al., 2022).
Moreover, this study can add to the overall scholarly and technological discussion of
Trustworthy AI and security. According to Liang et al. (2024) and Zhang (n.d.), formal methods
are the only possible defence against advanced data poisoning and backdoor attacks that can
have a negative impact on neural networks in the training process. This study encourages a
rigorous engineering process of AI development by being beyond empirical testing, which is
easily misled by adversarial examples. It changes the paradigm of training until it works to
specifying and verifying behaviour, and the development of AI follows the strict standards that
are used in the civil and aerospace engineering field. The results of this paper will be of
immediate interest to software engineers who are developing safety-critical systems, regulatory
agencies (including aviation and highway safety departments) who are looking to compile
certification requirements, and researchers who are trying to address the scalability shortcomings
of formal verification (Srivastava, 2023).

### 1.6 Scope of the Study

The given study focuses on the offline formal verification of Deep Learning architectures, to be
more precise, the Feedforward Neural Networks (FNNs) and the Convolutional Neural Networks


<!-- Page 10 -->

(CNNs), which are the backbone of the modern image classification systems. The research will
use a set of standard benchmark datasets as the MNIST dataset will be used as a control group to
validate and the German Traffic Sign Recognition Benchmark (GTSRB) as a real-life safety-
related automotive object. Verification properties are limited strictly to safety (output range
constraints), local robustness (resistance to adversarial perturbation in a specified epsilon ball),
and monotonicity (the logical consistency of the effects of input feature increases on the ultimate
output probabilities).
This exclusion specifically targets Recurrent Neural Networks (RNNs) and Transformer
architectures because of the fact that these models have a strong computational complexity when
verifying temporal dependencies due to the lack of research in this area (Maity, 2024).
Additionally, despite the fact that the study also recognises the existence of the so-called Reality
Gap and Implementation Gap that is presented by Dickson (2024) and Zhang (n.d.), the
experimental study is going to be conducted in a simulated software space. Physical testing -
This is outside the scope of this dissertation - on a real robot or real vehicle. The selection of
verification tools to be considered will be among the existing state-of-the-art open-source
solvers, especially Marabou and ERAN, and ProVe (Corsi et al., 2021) can be used to compare
the violation rates.
The structure of the dissertation is as follows:

- **a) Chapter Two: Literature Review gives a critical review of the body of knowledge that**

exists. It discusses the development of formal methods of the classical software to
machine learning, grouping approaches into precise (SMT -based) and inexact (Abstract
Interpretation) methods. It provides an overview of the major publications on the Reality
Gap and the validation of high-level tasks like Object Detection and Reinforcement
Learning and the existing limitations with respect to scaling and implementation bugs.

- **b) Chapter Three: Methodology describes the design of the research and the technical**

framework which is offered to be checked. It outlines mathematical formulation of the
safety properties, architecture of the neural networks chosen to investigate, dataset


<!-- Page 11 -->

(MNIST, GTSRB), and integration plan of the tools of interest (Marabou, ERAN). It also
determines the assessment values such as Verification Time and Violation Rate.

- **c) Chapter Four: Implementation and Results states the experimental information on the**

verification framework. It gives this quantitative examination of the robustness of the
models, visualises the adversarial instances found and compares how various solvers
perform. The computational costs are also discussed in this chapter along with the trade-
offs that were actually realised during the experiments.

- **d) Chapter Five: Discussion, Conclusion and Recommendations explains the findings with**

respect to the research questions and objectives. It does provide an overview of the main
results pertaining to the dependability of the testified models, presents the constraints that
were experienced in carrying out the research and also gives suggestions on the way
forward research, especially in the field of runtime verification and certified training
defences.

# CHAPTER TWO


## Literature Review

This article provides an introduction to the literature review.
The literature review is an important part of this dissertation, as it will help to place the current
study in the context of the wider scholarly discussion in the context of the safety and reliability
of Artificial Intelligence (AI) systems. With the growing adoption of deep learning technologies
across safety-critical applications, such as autonomous car driving or urban air transport, the
need to have strict assurance techniques has long off-topic discussion, turning into an immediate
industrial and regulatory demand. The chapter is a critical review of the body of knowledge,


<!-- Page 12 -->

synthesising the results of the foundational studies, systematic reviews, and new experimental
investigations. It is organised in a way that it takes one through the conceptual development of
the field, starting with the initial concepts of AI safety and the inability to test empirically and
progressing to the detailed mathematical environment of formal verification. The review strictly
evaluates the dichotomy of complete and incomplete verification strategies, the effectiveness of
the existing tools, including Marabou and ERAN, and the analysis of the use of the mentioned
tools on simple classification networks as well as complex Deep Reinforcement Learning (DRL)
agents. In addition to this, this chapter names and examines the ubiquitous So-called Reality Gap
and Implementation Gap which is emphasised in modern literature and implies that proofs of
mathematical safety do not always translate to operational reliability because of modelling
abstractions and software errors. The following themes can enable the literature review to
provide the theoretical background behind the proposed research framework and indicate the
lack of comparative assessment and practical application that this study seeks to fill the gaps.

### 2.2 Artificial Intelligence in Safety-Critical Systems.

The introduction of Artificial Intelligence (AI) to safety-critical systems symbolizes a shift of
paradigm in engineering as an explicitly programmed logic is replaced by data-based induction
of behaviour. The room to error is zero in sectors like aviation, healthcare and autonomous
transportation, where a system malfunction or failure might lead to a massive loss of life or a
huge economic loss. Conventional safety-critical software is based on determinism and
traceability, with each line of code being traceable to a particular requirement and checked on
exhaustive test cases. Nonetheless, the emergence of Deep Learning (DL) has added a layer of
stochasticity and opaque nature to the existing safety requirements. According to Huang et al.
(2020), the first threat of these systems lies in the fact that Deep Neural Networks (DNNs) have
the characteristic of a black box in that their decision boundary is not defined by logical rules to
follow, but instead by millions of floating-point parameters. This imprecision makes the
conventional safety certification standards, including the ISO 26262 standard in the automotive
field or the DO-178C standard in airborne systems, fairly unusable as they exist today (Davidoff
et al., 2024). As a result, the literature points out the fact that the notion of safety in AI cannot be


<!-- Page 13 -->

retrofitted with the help of post-hoc testing but should be a property inherent in the design and
verification process. The existing scholarly opinion indicates that although AI is more efficient in
perception and control tasks than conventional algorithms, it is not yet ready to use in the context
of safety and critical scenarios unless there is a solid framework to ensure behaviour in the
worst-case scenario (Liang et al., 2024).

### 2.3 Machine Learning and Deep Neural Networks.

Deep Learning (DL) and more broadly, Machine Learning (ML) has become the new paradigm
of tackling high-dimensional problems including image classification, natural language
processing and nonlinear control. Deep Neural Networks (DNNs) are universal function
approximators, i.e. they can learn complicated mappings between inputs and outputs, by using a
back-propagation and gradient-descent process to do so. Structurally, they consist of various
layers of neurons connected by weights and biases with the activation functions, most often the
Rectified Linear Unit (ReLU), between layers to allow the modelling of nonlinear relationships
(Maity, 24). Although this architecture provides DNNs with the ability to deliver state-of-the-art
performance on benchmarks, it is also highly vulnerable. The input space tends to be of high
dimension; the network sparse sampling is overtraining the network, whatever the extent of the
training, only a small portion of the possible input configurations are represented. This
phenomenon is what causes the appearance of so-called adversarial examples, which are input
data that are mathematically perturbed, but are perceptually identical to valid data, to a human
viewer, and yet cause the network to confidently make an incorrect prediction of them
(Srivastava, 2023). It has been found in the literature that these adversarial vulnerabilities are not
just rare edge cases and are systemic weaknesses of how DNNs are built to form decision
boundaries. In contrast to human cognition, which is based on semantic features (shapes,
concepts), DNNs can easily break down on noisy brittle high-frequency textural features. Such
inherent lack of touch between human anticipation and machine functioning requires a method of
verification that is mathematically, but does not empirically investigate the input space.


<!-- Page 14 -->


### 2.4 AI Systems Safety, Reliability and Trustworthiness.

Safety, reliability, and trustworthiness are different concepts although they are associated with
each other as they apply to AI systems. Safety is generally understood to mean the lack of
disastrous results to the user or the environment and is typically formalised as the kind of
property that the system will never reach a specified unsafe state (e.g., a collision). Reliability is
a statistic that is used to measure how the system can effectively execute its intended role within
given conditions over a given time span which is normally quantified in terms of Mean Time
Between Failures (MTBF) (Zhang  &  Li,  2020). The broader, socio-technical term of
trustworthiness includes the notions of safety, reliability, security, privacy, and explainability,
which is a criterion to understand whether a human operator may trust the decisions of the AI
(Huang et al., 2020). The difference between the notions of robustness and that of verification is
vital in the literature. Robustness is more commonly considered a statistical quantity - the
frequency with which the model breaks with noise - whilst verification is a dichotomous
guarantee. The main contribution of Huang (n.d.) and Larsen et al. (2022) is that statistical
reliability is inadequate in safety-critical AI since an actual distribution of inputs in the real
world is non-stationary and open-ended. A self-driving car might prove to be statistically sound
in highways and catastrophic in a new construction site that is uncommon. Hence, the literature
suggests that a transition to Certified Robustness, in which a model has been proven robust to
any perturbation with magnitude of magnitude (typically based on an ℒ⁻ norm), be made, which
gives a lower bound on the reliability of the system which also applies irrespective of the input
distribution (Krichen, 2023).

### 2.5 Formal Methods of computing systems.

Formal methods are mathematically rigorous techniques that are used to specify, develop and
verify software and hardware systems. Historically based in logic, discrete mathematics and
theoretical computer science, this approach is aimed at proving that a system meets its
specification in all possible ways. The main techniques are Model Checking where a system is
modelled as a finite state machine, and thoroughly explored to identify the violations of
properties; Theorem Proving, which derives the connexion between the implementation and


<!-- Page 15 -->

specifications by using logical deduction; and Abstract Interpretation, which approximates the
programme semantics and proves the absence of certain error classes (Krichen, 2023). In
traditional software, formal verification has been able to prove some of the most important
aspects of software including microprocessors, encryption algorithms and flight control logic.
However, the use of such approaches to machine learning brings in its own unique problems:
according to Khlaaf and Ryan (2020), classical formal methods assume that software
specifications are explicit and have a predetermined logical structure. Conversely, machine-
learning systems are not programmed but induced by data and their requirements - e.g. identify a
pedestrian - are often informal instead of formal. The new subdiscipline of the Formal Methods
of AI can, in turn, develop methods that can reason about the nonlinear and continuous
mathematics of the neural network instead of the discrete Boolean calculus of conventional code
(Larsen et al., 2022; Namiot et al., 2022).
The major reason as to why formal verification is applied to machine learning is because testing
is not adequate. Dijkstra is correct in aphorism when he said that testing demonstrates the
existence of bugs, not their absence, but it is even more true when it comes to high-dimensional
neural networks. Some blind spots inevitably exist in the boundaries of the decisions that are
tested by means of empirical testing. Dickson (2024) and Raju (2025) argue that due to the
increased autonomy of AI systems in physical enactments, the legal and ethical conditions of
provable safety are inevitable. As an example, in the event of an autonomous vehicle crash, the
manufacturer should prove that they used the most strict, state-of-the-art practises to avoid the
accidents. Formal verification provides this rigor whereby it provides a certificate of safety: a
mathematical demonstration that, given certain model constraints, a certain failure mode will not
take place. In addition, it is possible to improve the interpretability of black-boxes with formal
verification. Through creating counter-examples that zone in on input areas that satisfy safety
properties, verification tools can be used to help an engineer comprehend failure modes of
models and optimize training processes, a phenomenon called verification-in-the-loop training
(Guidotti, 2023; Srivastava, 2023). Thus, the incentive is two-fold: to provide deployment
certification and also to provide diagnostic information in the development process.


<!-- Page 16 -->


### 2.7 Neural Network Formal Verification Techniques.

Neural networks are typically formally verified by determining that the inputoutput mapping f
(x) satisfies a property P on all inputs x in a domain D. This issue is normally presented as a
question of satisfiability: is there an x in D which makes f(x) break P? In case the solver does not
find such an x, then the network is considered to be safe. According to the literature, these
methods can be divided into two major categories: the exact (complete) and approximate
(incomplete) methods (Zhang and Li, 2020). Precise algorithms (typically based on either
Satisfiability Modulo Theories (SMT) or Mixed-Integer Linear Programming (MILP)) produce
sound and complete results, which ensures that any counter-example is found and eliminates the
false positives. However, they have the state-space explosion making them computationally
infeasible with large networks (NP-complete). Approximate methods on the other hand use
methods like an abstract interpretation or interval bound propagation to over approximate
network behaviour. Although they are computationally efficient and scalable, they can have false
positives, which makes them mark safe networks as not because they are approximated too
loosely (Srivastava, 2023). New studies focus on combining methods; that is, on hybrid methods
combining rapidity of approximation with accuracy of exact solutions, with iterative refinement
used to narrow down only where needed. The following methodological plurality emphasises the
privilege of the field, which is the tension between the power of guarantees and the testable
model size (Guidotti, 2023).

### 2.8 Deep Neural Networks Verification.

Neural network verification, especially with the activation of Rectified Linear Unit (ReLU) and
those based on this activation, has become a subject of research. The ReLU allowing the
encoding of the verification problem into a set of linear constraints makes this possible and
subsequently Solves the verification problem can be solved by specialized SMT solvers. The first
publication of the Simplex approach to the management of the non-convexities of ReLU


<!-- Page 17 -->

happened with Reluplex (Katz et al., 2017, cited in Guidotti, 2023) and made it possible to verify
the ACAS Xu airborne collision avoidance networks. This approach was later optimised using
tools like Marabou, which combines the bound tightening strategies, split-and-conquer strategies
to work with larger networks (Elboher et al., 2024). In addition to fully connected architectures,
Convolutional Neural Networks (CNNs), which dominate computer-vision problems, have been
verified with a lot of success. Weight sharing and pooling layers make it difficult to verify CNNs
since it flattens out the space structure during that verification. Such tools as ERAN (ETH
Robustness Analyzer of Neural Networks) use abstract domains: DeepPoly and DeepZ to
propagate geometric constraints through the convolutional layers, and thus certify robustness to
the attack of the
norm against datasets (MNIST and CIFAR-10) (Huang et al., 2020). In
spite of these developments, the literature recognises that the verification of state-of-the-art
networks (e.g. ResNet-50) is still a serious computational bottleneck. Recent work is also
looking into the concept of verification-aware training, where networks are trained with a set of
regularizers that, to a larger extent, make the networks more susceptible to verification so that
tight decision boundaries can be propagated in a much easier way (Liang et al., 2024).

### 2.9 Formal Verification in Reinforcement Learning Systems

Deep Reinforcement Learning (DRL) introduces a temporal dimension to the verification
problem, making it significantly more complex than verifying static classifiers. In DRL, an agent
interacts with an environment over a sequence of steps to maximize a reward, meaning that a
safety violation might not occur in a single step but as a result of a trajectory of actions. Corsi et
al. (2020, 2021) have been instrumental in defining frameworks for verifying DRL agents in
continuous control tasks. Their work on the "ProVe" (Property Verifier) tool demonstrates how to
check properties such as "the robot shall never collide with an obstacle" by unrolling the policy
network over a finite time horizon or by verifying invariant sets. Schmidt (2024) extends this to
"Causal Reinforcement Learning," attempting to verify not just the correlation between state and
action, but the causal mechanism, ensuring that the agent's decision logic is robust to
environmental interventions. A key challenge identified in this sub-field is the "state explosion"
caused by the environment dynamics; verifying the agent is useless if the environment model is
L_∞


<!-- Page 18 -->

unknown or infinite. Therefore, DRL verification often relies on "Bounded Model Checking"
(checking safety for k steps) or assumes a simplified, linearized model of the environment
dynamics (Le et al., 2025). The literature highlights a gap in verifying DRL agents in "mapless
navigation" scenarios, where the input is raw sensor data (e.g., LiDAR) rather than coordinate
states, requiring the integration of perception verification with control logic verification (Corsi et
al., 2020).

### 2.10 Verification Tools, Frameworks, and Model Checking Approaches

The landscape of verification tools has expanded rapidly, with various open-source frameworks
vying for dominance in the "VNN-COMP" (Verification of Neural Networks Competition).
Marabou is widely cited as a versatile SMT-based solver that supports various activation
functions and topologies, making it a standard benchmark for exact verification (Elboher et al.,
2024). ERAN, developed by the SRI Lab at ETH Zurich, represents the state-of-the-art in
abstract interpretation, utilizing custom domains like Zonotopes to achieve superior scalability
on image classification tasks (Huang et al., 2020). ProVe and VeriNet focus on the specific
requirements of robotics and DRL, offering features to analyze reachability in continuous spaces
(Corsi et al., 2021). Neurify and Ai2 are other notable tools that use symbolic interval analysis.
The literature also discusses "Model Checking" approaches, specifically probabilistic model
checkers like PRISM or Storm, which are used when the system involves stochastic transitions
(Le et al., 2025). However, these traditional model checkers often struggle with the sheer size of
neural networks. Consequently, the trend is towards "Neural-Symbolic" verification frameworks
that abstract the neural network into a smaller discrete model that can be fed into a classical
model checker. A critical evaluation of these tools by Srivastava (2023) and Zhang and Li (2020)
reveals that while many tools perform well on academic toy examples (e.g., MNIST), their
performance degrades exponentially with network depth, often timing out on real-world
architectures. This "scalability barrier" remains the single most significant hurdle preventing the
industrial adoption of formal verification tools.


<!-- Page 19 -->


### 2.11 Limitations and Challenges of Formal Verification for AI Systems

Despite the mathematical rigor of formal verification, the literature identifies profound
limitations that challenge its practical utility. Foremost is the "Reality Gap", articulated by
Dickson (2024) and Viot et al. (2022). They argue that a formal proof is only as good as the
abstractions used to construct it. If the mathematical model of the perturbation does not
accurately reflect the physical noise in the real world (e.g., lens flare, fog, sensor degradation),
the proof of safety is vacuous. A verified model can still fail if the verification specification was
incomplete or incorrect. Secondly, the "Implementation Gap" (Zhang, n.d.) points out that
verification tools often operate on a high-level representation of the model (e.g., an ONNX file),
not the compiled binary running on the hardware. Bugs in the deep learning framework
(TensorFlow/PyTorch) or the GPU drivers can introduce errors that are invisible to the
verification tool. Thirdly, Scalability remains unresolved; exact verification is NP-complete, and
approximate methods often yield bounds too loose to be useful for safety-critical control
(Krichen, 2023). Finally, there is the "Specification Problem": for many perceptual tasks, it is
difficult to formally define what "correct" behavior is. Unlike a collision avoidance system
where "distance > 0" is a clear rule, defining "correct classification of a pedestrian" in logic is
impossible without a formal description of all possible pedestrians, leading to a reliance on proxy
metrics like robustness which may not fully capture semantic safety (Larsen et al., 2022).

### 2.12 Review of Related Works

The body of research surrounding the formal verification of deep learning models is diverse,
spanning theoretical algorithmic development to applied safety cases in robotics and aerospace.
This section critically analyses key studies to map the current state of the art.
Corsi et al. (2020, 2021) have made significant contributions to the verification of Deep
Reinforcement Learning (DRL). In their 2020 study, they introduced a formal verification
approach for trajectory generation, utilizing interval analysis to guarantee that a robot arm would
not breach safety envelopes. Their subsequent 2021 work expanded this to "ProVe," a tool
specifically designed for verifying neural networks in safety-critical tasks. A key strength of their
methodology is the focus on the "Violation Rate" as a metric, moving beyond binary safe/unsafe


<!-- Page 20 -->

judgments to quantify risk. However, their work is primarily demonstrated on relatively low-
dimensional control tasks, leaving the scalability to high-dimensional visual inputs in DRL an
open question.
Huang et al. (2020) provided a seminal survey that categorized the safety and trustworthiness
landscape. Their analysis is pivotal in distinguishing between verification (mathematical proof)
and validation (testing), arguing that current verification techniques are often too
computationally expensive for real-time monitoring. They introduced the concept of "local
robustness" as the primary verifiable property for DNNs. While comprehensive, their review
primarily focused on static image classifiers, with less emphasis on the temporal aspects of
recurrent systems or control loops which are critical for autonomous systems.
Elboher et al. (2024) addressed the verification of object detection networks, a significantly more
complex task than simple classification due to the regression output required for bounding boxes.
They demonstrated that existing SMT-based solvers could be adapted for this purpose but
highlighted that the "Intersection over Union" (IoU) metric introduces non-linearities that are
difficult for linear solvers to handle efficiently. Their work is crucial for identifying that object
detectors have unique vulnerability modes distinct from classifiers, yet their experimental results
were limited to smaller backbone networks, illustrating the persistent scalability challenge.
Davidoff et al. (2024) explored the application of formal methods in Urban Air Mobility (UAM).
Their work is distinct in its application-focused approach, arguing that for UAM to be certifiable,
verification must move beyond component-level analysis to system-level guarantees. They
synthesized trends in runtime monitoring, suggesting that offline verification must be
complemented by online "shields." A limitation of their study is that it is largely a survey of
feasibility rather than a proposal of a novel verification algorithm, serving more as a roadmap for
future integration than a technical solution.
Dickson (2024) and Viot et al. (2022) offer critical "counter-narratives" to the verification hype.
Dickson argues that the formal verification of AI is fundamentally limited by the inability to
formally specify the "real world," leading to a false sense of security. Viot et al. provide
empirical evidence of the "Reality Gap," showing instances where verified networks failed due


<!-- Page 21 -->

to fault tolerance issues in the hardware implementation. These studies are essential for
grounding the dissertation in realism, checking the optimism of algorithmic papers with
engineering constraints.
Le et al. (2025) and Schmidt (2024) push the boundaries of verification into "explainability" and
"causality." Le et al. propose a "verification-guided falsification" framework, using formal tools
not to prove safety, but to efficiently find counter-examples that human testers would miss. This
represents a pragmatic shift from "proof" to "debugging." Schmidt’s work on Causal RL attempts
to verify the reasoning process of the agent, not just the output, addressing the "black box"
opacity problem directly. However, Causal RL is still a nascent field, and the verification
methods proposed are highly theoretical with limited large-scale empirical validation.
Zhang and Li (2020) and Srivastava (2023) provide extensive systematic reviews that benchmark
the performance of various solvers. Zhang and Li’s review is particularly valuable for its
taxonomy of safety properties (robustness, reachability, stability). They conclude that while
"local robustness" is the most studied property, it is often insufficient for safety-critical control,
where "reachability" (ensuring the system never reaches an unsafe state) is more relevant but
harder to verify. Srivastava corroborates this, highlighting that most tools are optimized for
ReLU networks and struggle with other activation functions like Sigmoid or Tanh, limiting their
architectural applicability.
Maity (2024) and Raju (2025) discuss the intersection of formal methods and security. Maity
emphasizes the role of verification in detecting "backdoors" inserted during training, a security
threat that traditional testing cannot find. Raju’s work reinforces the need for verification in
"safety-critical AI," but also notes the high barrier to entry for practitioners due to the complexity
of tools like Isabelle/HOL or Coq when applied to neural networks. Both authors point to a
"usability gap" where formal methods remain the domain of experts rather than practicing
software engineers.
Larsen et al. (2022) in their work "Formal Methods Meet Machine Learning" attempt to bridge
the two communities. They propose a unified semantics for learning and verification, arguing
that learning itself can be viewed as a form of synthesis. Their work is highly theoretical and


<!-- Page 22 -->

foundational, providing the logical basis for why verification of ML is even possible, but it lacks
immediate implementation recipes for practitioners.
Guidotti (2023) and Liang et al. (2024) focus on the regulatory and certification aspects. Guidotti
argues that verification should be integrated into the "CI/CD" pipeline of ML Ops, ensuring that
every model update is re-verified. Liang et al. discuss the implications for secure AI, suggesting
that formal proofs could serve as "digital certificates" for AI models in a marketplace. These
works highlight the operational gap: even if we can verify a model, we lack the industrial
workflows to make verification a standard part of the lifecycle.
Namiot et al. (2022) and Khlaaf and Ryan (2020) provide practical guidance on applying these
methods in automotive contexts. Khlaaf and Ryan’s work is notable for mapping formal
verification outputs to ISO 26262 safety cases, a crucial step for industrial adoption. However,
they acknowledge that current tools cannot yet support the full complexity of an autonomous
driving perception stack (e.g., LiDAR fusion), limiting verification to smaller control sub-
modules.
Krichen (2023) explores the feasibility of formal methods across different ML architectures,
including Support Vector Machines (SVMs) and Decision Trees, not just Neural Networks. This
comparative perspective is valuable, showing that while NNs are harder to verify, they offer
performance benefits that justify the verification cost. The study concludes that for extremely
safety-critical logic, simpler, verifiable models (like Decision Trees) might be preferable to
DNNs, a trade-off that is central to the design of safe systems.
Zhang (n.d.) (Research Statement) focuses on the "correctness of code" built on deep learning
platforms. This work is unique in separating the verification of the model from the verification of
the training software. Zhang argues that a verified model is useless if the inference engine (e.g.,
TensorFlow Lite) has bugs. This "system-level" verification perspective is often missing in pure
algorithmic papers which assume an ideal execution environment.
Wang et al. (2018) (cited within broader surveys like Huang et al., 2020) and Weng et al. (2018)
(cited in Corsi et al., 2021) represent the algorithmic core of the field, developing the bound


<!-- Page 23 -->

propagation techniques (like CROWN or Fast-Lin) that power modern solvers. Their work is
foundational, establishing the mathematical proofs that allow for efficient incompleteness.
However, these earlier works often focused on small datasets (MNIST), and the transition to
ImageNet-scale verification remains an active research frontier.

### 2.13 Summary of Related Works

Table 2.1: Summary of Related Scholarly Works in Formal Verification of Deep Learning
Author(s
) & Year
R e s e a rc h
T i t l e
/
Focus
Methodology
Contributio
ns
Results
Gaps Identified
Corsi et
a
l
.
(2021)
F o r m a l
Verification
of NN for
S a f e t y -
C r i t i c a l
T a s k s
(ProVe)
Interval Algebra,
R e a c h a b i l i t y
Analysis
Developed
'ProVe' tool;
introduced
' Vi o l a t i o n
Rate' metric.
Successfull
y verified
s a f e t y
properties
for ACAS
X u
a n d
r o b o t i c
navigation
tasks.
Limited scalability
t o
h i g h -
dimensional visual
inputs; relies on
estimated bounds.


<!-- Page 24 -->

Huang et
a
l
.
(2020)
A Survey of
Safety and
Trustworthi
n e s s
o f
DNNs
S y s t e m a t i c
Literature Review

## (Slr)

Comprehensi
ve taxonomy
o f s a f e t y,
verification,
and testing
methods.
Established
t
h
e
distinction
b e t w e e n
l o c a l
robustness
and global
s a f e t y ;
categorized
solvers.
Verification of
temporal/recurrent
networks is under-
explored; lack of
r u n t i m e
benchmarks.
Elboher
e t
a l .
(2024)
F o r m a l
Verification
of DNNs for
O b j e c t
Detection
S M T - b a s e d
V e r i f i c a t i o n
( M a r a b o u
adaptation)
A d a p t e d
classification
solvers for
regression/
o b j e c t
d e t e c t i o n
tasks.
Ve r i f i e d
properties
of robust
b o u n d i n g
b
o
x
regression.
"Intersection over
U n i o n " n o n -
linearities are
difficult to verify;
limited to small
backbones.
Author(s
) & Year
R e s e a rc h
T i t l e
/
Focus
Methodology
Contributio
ns
Results
Gaps Identified


<!-- Page 25 -->

Davidoff
e t
a l .
(2024)
Supporting
F o r m a l
Methods for
M L
i n
Urban Air
Mobility
Domain Survey &
F r a m e w o r k
Proposal
P r o p o s e d
integration
o f f o r m a l
methods into
U
A
M
certification.
Connected
M
L
verification
needs with
aerospace
s a f e t y
standards

## (Do-178C)

.
T h e o r e t i c a l
framework only;
lacks empirical
evaluation of a
specific UAM
verification tool.
Dickson
(2024)
Limitations
on Formal
Verification
f o r
A I
Safety
Critical Analysis /
P h i l o s o p h i c a l
Argument
Analyzed the
" R e a l i t y
G
a
p
"
b e t w e e n
f o r m a l
models and
p h y s i c a l
world.
Argued that
f o r m a l
p r o o f s
c a n n o t
guarantee
s a f e t y
a g a i n s t
unmodeled
p h y s i c a l
dynamics.
S u g g e s t s
limitations but
o f f e r s
n o
a l g o r i t h m i c
solution to bridge
the reality gap.
Author(s
) & Year
R e s e a rc h
T i t l e
/
Focus
Methodology
Contributio
ns
Results
Gaps Identified


<!-- Page 26 -->

Le et al.
(2025)
Verification-
G u i d e d
Falsification
for Safe RL
Hybrid Verification
& Falsification
C o m b i n e d
m o d e l
c h e c k i n g
w
i
t
h
adversarial
search.
Improved
detection of
f a i l u r e
modes in
RL policies
compared
to random
testing.
F o c u s e s
o n
f a l s i f i c a t i o n
(finding bugs)
r a t h e r
t h a n
guaranteeing total
safety (proof).
Zhang &
Li (2020)
Testing and
Verification
o f

## N N -

b a s e d
S a f e t y -
C r i t i c a l
Software
S y s t e m a t i c
Literature Review
Quantitative
analysis of
950 papers
o n

## T & V

tools.
Identified
that most
r e s e a r c h
focuses on
o f f l i n e
verification
, neglecting
r u n t i m e
aspects.
S i g n i f i c a n t
"Implementation
G a p " b e t w e e n
a b s t r a c t
verification and
compiled code
safety.
Author(s
) & Year
R e s e a rc h
T i t l e
/
Focus
Methodology
Contributio
ns
Results
Gaps Identified


<!-- Page 27 -->

Schmidt
(2024)
F o r m a l
Verification
of Causal
R
L
Controllers
Causal Inference &
F
o
r
m
a
l
Verification
A p p l i e d
verification
to Causal RL
models to
e n s u r e
c a u s a l
robustness.
Demonstrat
e d
t h a t
c a u s a l
m o d e l s
offer better
verification
properties
t
h
a
n
s t a n d a r d
RL.
A p p r o a c h i s
highly theoretical;
Causal RL is not
yet standard in
industry.
Viot et
a
l
.
(2022)
New threat
on formal
verification:
E x a m p l e
a n d f a u l t
tolerance
Empirical Case
S
t
u
d
y
( A u t o n o m o u s
Driving)
T e s t e d
v e r i f i e d
networks on
h a r d w a r e
with fault
injection.
S h o w e d
t
h
a
t
"verified"
models can
fail due to
h a r d w a r e
faults (bit
flips).
E x i s t i n g
verification tools
ignore hardware/
implementation
layer faults.
Author(s
) & Year
R e s e a rc h
T i t l e
/
Focus
Methodology
Contributio
ns
Results
Gaps Identified


<!-- Page 28 -->

M a i t y
(2024)
N e u r a l
N e t w o r k s
Verification:
Perspectives
f
r
o
m
F o r m a l
Method
Methodological
Review
A n a l y z e d
S M T a n d
A b s t r a c t
Interpretatio
n
applicability
to NNs.
Highlighted
the trade-
off between
completene
ss (SMT)
a
n
d
scalability
(Abstract
Interpretati
on).
Security aspects
(backdoors) are
often ignored in
standard safety
verification.
Srivasta
va (2023)
F o r m a l
Verification
o f
M L
Models: A
Comprehens
ive Survey
Comprehensive
Survey
R e v i e w e d
verification
across NNs,
Trees, and
G a u s s i a n
Processes.
Comparativ
e
l
y
a n a l y z e d
verification
difficulty
a c r o s s
d i f f e r e n t
ML model
types.
Lack of unified
benchmarks for
c o m p a r i n g
"Violation Rates"
across different
toolsets.
Author(s
) & Year
R e s e a rc h
T i t l e
/
Focus
Methodology
Contributio
ns
Results
Gaps Identified


<!-- Page 29 -->

L a r s e n
e t
a l .
(2022)
F o r m a l
M e t h o d s
M
e
e
t
M a c h i n e
L e a r n i n g

## (F3Ml)

T h e o r e t i c a l
Framework
P r o p o s e d
u n i f i e d
s e m a n t i c s
for learning
a
n
d
verification.
F r a m e d
learning as
a synthesis
p r o b l e m
amenable
to formal
analysis.
H i g h - l e v e l
abstraction; lacks
concrete tooling
for engineering
practitioners.
Guidotti
(2023)
Verification
of Neural
N e t w o r k s
for Safety-
C r i t i c a l
Domains
W o r k s h o p /
Methodological
Paper
P r o p o s e d
"Verification
-in-the-loop"
f
o
r
continuous
development
.
Emphasize
d the need
f
o
r
integrating
verification
i
n
t
o
M L O p s
pipelines.
P r a c t i c a l
implementation of
such pipelines in
i n d u s t r y
i s
minimal.
Liang et
a
l
.
(2024)
F o r m a l
M e t h o d s
a
n
d
Verification
Techniques
for Secure
AI
S e c u r i t y
&
R e l i a b i l i t y
Analysis
Focused on
verification
as a defense
a g a i n s t
adversarial
attacks.
Connected
verification
w
i
t
h
cybersecuri
t
y
guarantees.
Does not address
the computational
cost of verifying
against adaptive
attacks.
Author(s
) & Year
R e s e a rc h
T i t l e
/
Focus
Methodology
Contributio
ns
Results
Gaps Identified


<!-- Page 30 -->

K h l a a f
& Ryan
(2020)
F o r m a l
verification
o f
t h e
l e a r n e d
m o d e l :
P r a c t i c a l
guidance
I n d u s t r i a l
G u i d a n c e
/
Whitepaper
M a p p e d
f o r m a l
methods to

## Iso 26262

automotive
standards.
Provided a
pathway for
certification
o f
M L
components
.
C u r r e n t t o o l s
cannot verify the
full perception
stack required for
ISO compliance.
Author(s
) & Year
R e s e a rc h
T i t l e
/
Focus
Methodology
Contributio
ns
Results
Gaps Identified


<!-- Page 31 -->


### 2.14 Research Gap

Synthesizing the extensive literature reviewed, a critical tripartite research gap emerges that this
dissertation seeks to address. First, while there is a proliferation of verification tools (Marabou,
ERAN, ProVe) and theoretical algorithms, there is a distinct lack of comparative, empirical
studies that rigorously evaluate the "Violation Rate" and "Scalability" of these tools on identical,
safety-critical benchmarks. Most studies, such as those by Elboher et al. (2024) or Corsi et al.
(2021), propose a new method and demonstrate its superiority in isolation, but do not
systematically benchmark how different classes of solvers (SMT-based vs. Abstract
Interpretation-based) perform when detecting specific safety violations in standard CNN
architectures. This lack of a unified evaluation framework makes it difficult for practitioners to
select the appropriate tool for a given safety constraint.
Second, the literature reveals a profound "Reality Gap" and "Implementation Gap" (Dickson,
2024; Zhang, n.d.; Viot et al., 2022) that remains largely unaddressed in experimental settings.
Existing research predominantly focuses on the mathematical correctness of the abstract neural
network model (the weights and biases in isolation). However, there is a scarcity of research that
attempts to verify the model and simulate the operational failures that occur due to the
disconnect between the formal specification (e.g., L_∞ balls) and realistic semantic
perturbations. The current body of knowledge has identified this gap theoretically but has
provided few practical frameworks for "Verification-Guided Falsification" (Le et al., 2025) that
can be easily adopted to stress-test these formal guarantees in a simulated environment.
Finally, the domain of Deep Reinforcement Learning (DRL) verification remains under-explored
compared to static image classification. While Corsi et al. (2020, 2021) and Schmidt (2024) have
laid the groundwork, the application of formal verification to DRL agents in high-dimensional,
mapless navigation tasks is still in its infancy. Current approaches often require simplifying the
environment dynamics to make verification tractable, thereby reducing the validity of the safety
guarantee. There is a clear need for a research intervention that applies state-of-the-art
verification tools to DRL agents and quantifies the trade-off between the strictness of the safety
property and the agent's performance, providing a more holistic view of "Safe RL" that balances


<!-- Page 32 -->

reward maximization with provable constraints. This dissertation aims to fill these gaps by
designing a framework that not only implements these verification techniques but subjects them
to a rigorous, comparative evaluation to determine their practical viability in safety-critical
systems.


<!-- Page 33 -->


# CHAPTER THREE


## Research Methodology


### 3.1 Introduction

This dissertation will have the primary purpose of designing, implementing, and strictly
evaluating a formal verification framework that provides mathematical guarantees of the safety
and reliability of deep learning models. As shown in the previous chapters, the stochastic nature
of deep neural networks and their susceptibility to adversarial examples necessitate a change in
perspective in the traditional methods of empirical testing to a more rigorous and proof-based
method of verification. The current chapter describes the systematic research methodology that
was used to achieve these goals hence combining the theoretical backgrounds of formal
approaches, with the practical engineering of machine learning systems. It describes the research
design, the architectural structure of the suggested verification system, the data sets that will be
used to benchmark, and mathematical definition of the safety properties that will be checked. In
addition, this chapter also gives a thorough exposition of the formal logic to encode the neural
networks as Satisfiability Modulo Theories (SMT) problems, the abstraction methods applied to
reachability analysis and the evaluation metrics that are established to measure safety breach and
computational efficiency. Placing the methodology in the paradigm of Design Science Research,
the given study aims at generating a working artefact, which is called the verification pipeline,
and which could detect the vulnerabilities of current models, as well as compare the performance
of the best solvers to a safety-critical criterion. The methodological choices presented in this case
are explained in terms of the critical analysis of the Reality Gap and Implementation Gap, thus
making sure that the experimental design ensures the rigour of the theoretical verification
algorithms, as well as their practical limitations in the simulated environment of the operation.
The research design and methodology will be presented in the following section.


<!-- Page 34 -->

The research was based on quantitative, experimental methodology that is incorporated in the
Design Science Research paradigm. Design Science Research is chosen as the most suitable
methodological framework since the key goal of the work is the creation and evaluation of a new
artefact a formal verification framework, which should be designed to tackle the lack of safety
assurances with black-box AI systems. In contrast to the study of pure positivism, where the goal
is only to observe and explain some natural phenomena, Design Science implies a strict and
stringent construction of a system aimed at changing the state of the world, in this case, the
transition of unsafe AI into verified AI, and evaluating its usefulness and efficiency. The study is
systematic, starting with the mathematical description of safety specifications, then moving on to
implementation of the algorithm of the verification engine, and then concluding with the
verification of the system on real-life standards. This positive method allows direct manipulation
of the independent variables, which include network depth, the type of activation-function, and
the amount of perturbed variables to be able to track their effects on the dependent variables that
are the verification time and the probability of success in the proofs.
A comparative analysis strategy is another strategy incorporated in the methodological approach.
To verify the suggested framework, the research does not simply use a solitary validation tool on
its own, but compares the performance of precise, complete verification tools, specifically those
based on the SMT solvers, specifically Marabou, with the over-approximate, incomplete
techniques, specifically abstract interpretation using ERAN. This comparative design is
necessary to answer the research questions that will be related to the trade-off elements of
completeness and scalability that will be identified in literature. The study identifies algorithmic
efficiency in the variables of interest by exposing the same neural-network structures to varied
verification algorithms under the same constraints. In addition, the method also includes a
Verification-Guided Falsification element, according to which a failure to verify a property is not
considered simply as a negative outcome but is used to produce counter-examples or adversarial
input that provides diagnostic information on the vulnerability of the model. This two-pronged
strategy, that aims at both mathematical demonstrations of stability and material instances of
failure, is the guarantee of a thorough evaluation of the model reliability that is not merely a
measure of accuracy.


<!-- Page 35 -->


### 3.3 System architecture and Framework design.

This research has its conceptual framework that can be considered as a modular pipeline, which
takes a trained neural network and a set of safety specifications and turns them into a formal
logic problem, which will in turn be solved to produce a safety certificate or a counter example.
System architecture includes four different and sequential modules, which cover a certain stage
of verification process. Its architecture is agnostic to the underlying deep-learning framework,
whether it is PyTorch or TensorFlow, since the Open Neural Network Exchange (ONNX) format
is used as an interchangeable format between the two. This will guarantee that the framework
can be extended and expanded to the wider implementation gaps identified in the recent
scholarship.
The elements of the architecture are as follows:

- **a) Training and Export Module: This first module will be charged with the responsibility of**

training the target deep-neural networks through conventional back-propagation methods.
This module unlike traditional training pipelines also has special hooks to export the
trained model weights and biases to ONNX in order to eliminate training-specific, non-
deterministic layers such as Dropout or Batch Normalisation which might undermine the
determinism of inference. This step makes issues of code correctness by making the
artefact to be verified a deterministic graph of computations that is static.

- **b) Specification and Parsing Module: This is the component that changes the high-level**

safety requirements into formal mathematical constraints. It also uses a property parser to
specify the input preconditions which define the valid state space and the output
postconditions which define the safety envelope. These specifications are expressed as a
domain-specific programming language called VNN -LIB standard, which is designed to
express neural-network properties so as to be compatible with many solvers.

- **c) Verification Engine: This is the main computational engine in which verification**

algorithms are stored. It combines two different types of solvers: an SMT solver that
performs precise verification and an abstract-interpretation analysers that performs


<!-- Page 36 -->

incomplete but efficient verification. The engine takes in the ONNX model and the VNN-
LIB specifications and it tries to demonstrate that the postconditions are true of all inputs
that have the preconditions met.

- **d) Result Analysis and Visualisation Module: The last module is what interprets the output**

of the solver. In the case of satisfied property, a safety certificate is created. On the other
hand, in the event of a violation of property, a particular input vector, the counter-
example, which brought forth the violation, is obtained. It is a counter-example
modularisation that simplifies studying the Reality Gap, thus assessing the violation to a
realistic physical situation or a mathematical artifact.

### 3.4 Data Sources and Data Description.

To achieve the desired reproducibility and comparative validity, the current study is using well-
known benchmark datasets that represent increasingly more sophisticated and safety-critical
situations. The choice of these corpora is based on the principle of benchmarking of new
methods with the standards. The sources of data are categorised as baseline benchmark to
validate the algorithms and domain specific benchmark to test the safety. The main datasets that
are utilised in this work are:

- **a) MNIST (Modified National Institute of Standards and Technology database): This is a**

digit-recognition dataset but, as a baseline of formal verification, MNIST. It contains
70,000 grayscale images of handwritten digits; its low dimensionality allows the use of
powerful verification methods which would otherwise take too long to run on large data
sets. It is therefore used as the calibration set to determine the performance of the solvers
at baseline.

- **b) GTSRB (German Traffic Sign Recognition Benchmark): In order to fill the safety-critical**

aspect mentioned in the research title, the paper makes use of the GTSRB dataset. The
images in this collection are more than 50,000 and cover 43 categories of the road signs
including Stop, Speed Limit, and Yield. The stakes of the dataset are clearly high, and
misclassification in the real-life domain will trigger disastrous failure. Pre-processing of


<!-- Page 37 -->

images to a standard resolution is done to allow the processing of complex computation
during verification.

- **c) ACAS  Xu (Airborne Collision Avoidance System): As is customary with previous**

research in safety-critical systems, the dataset of the ACAS also has been incorporated in
the study, assuming that the necessary computational resources are available. The dataset
is a control problem (unmanned aircraft) which is tabular (each control variable is sensor
data e.g., distance, angle, etc.) and the control variable outputs control variables (steering
commands). It forms the standard of the industry by which reachability analysis of safety-
critical control systems is benchmarked. Pre-processing of data is an important procedure
of the formal verification. Contrary to the traditional machine learning, where data are
usually normalised to mean zero and a variance of one, verification requires accurate
information on input limits.
As a result, all image data are brought to a constant range which is normally zero to one. This
deterministic bounding is necessary due to the fact the logic of verification is based on interval
arithmetic; unbounded or undefined inputs would create infinite search spaces, making them
infeasible.

### 3.5 Feature Engineering and Model Representation.

In the framework of deep-learning verification, feature engineering has a significant deviation
with that used in conventional machine learning. The raw pixel intensity of images or sensor
values of the control system are the features and the representation is the way these continuous
values are represented in the logic of the verifier. The main difficulty that has been highlighted in
the literature is that neural networks are ran on a point by point basis, yet verification has to be
run on sets of points or regions. To this end, the methodology uses certain techniques of
abstraction to provide a mathematical model of feature space. The major method of
representation adopted is the L infinity norm ball. To ensure robustness, the system does not
analyse a single input but analyses an infinite number of inputs which lie within a small distance


<!-- Page 38 -->

of the original input. This area is mathematically represented as a hyperbole that maintains the
original picture. This representation allows the verifier to measure local robustness and ensure
that regardless of the manner in which the pixels are perturbed within this hypercube, either by
noise, sensor error, or an adversarial attack, the verifier does not affect the decision made by the
model. This adversarial input space has a mathematical definition as follows:

In which we define the set of all perturbed inputs as the set of all possible x inputs that can be
altered by an attacker as the set of all xes, S, the original clean input as x, the modified input as x
+, and the norm to the ∞ as the L norm to ensure the change in each pixel does not exceed
.
The methodology also uses the abstract domains to represent internal features, to reduce the
black-box models obscurity. The DeepPoly and Zonotope abstract domains are used in particular.
These geometrical constructs surround the real values of the neurons activation. The framework
is able to calculate upper and lower values of the output layer by propagating the shapes across
the network rather than by independent values. When the lower bound of the correct class strictly
outweighs the upper bounds of all other classes, then the correct class has been shown to be safe.
This abstraction is essential to scalability, since it transforms the complex, non-linear interface of
the neural network to manageable linear constraints.

### 3.6 Formal Verification Methodology.

The crux of this study lies in the formalisation of the neural network and the safety properties
into a set of logic which can be determined. The methodology separates the verification of the
structural code of the network, and the verification of the functional behaviour of the weights. In
this section, functional verification of the trained model is focused on. The verification problem
is stated as finding a counterexample: an input which meets the above-stated constraints but does
not meet the safety property. In case the solver can show that there is no such entry, the model is
said to be safe. The non-linearity presented by the Rectified Linear Unit (ReLU) activation
function is dealt with by the verification logic. The piecewise linearity in ReLU makes the
verification problem nonlinear and non-convex and NP-complete. To address this, the
methodology will use Simplex Method together with ReLU splitting, which is used in the
Ⅎc{X}  =  { x′￼  ∈Ⅎo{R}^n  ∣| x′￼  − x |_∞≤ϵ}
x+


<!-- Page 39 -->

Marabou solver. This method approximates every ReLU neuron as having two potential states-
active or inactive. The solver performs a case analysis splitting up the problem into sub-problems
where the bounds of a neuron include a zero. The formal statement of the verification query is
intended to prove that the score of the correct class is always greater than the score of another
one. The solver also wants to know any case when this is not the case. This goal is formulated in
the following way:

In this equation the existential quantifier will be seeking an input x which the region will be in
the form of a stipulation. The variable f is used to acquire the neural network, the variable j is
any false label of the classes and the variable c is the correct target label of the classes. The
inequality is expressed as the solver is trying to achieve a situation where the confidence score
allocated to the wrong class is higher or the same as that of the correct class. The occurrence of
such a value proves the fact of the existence of a safety violation. The checking practise follows
a Deepening strategy. The first step of the process is the efficient but incomplete Symbolic
Interval Propagation method that is carried out. In the case of this process proving the property,
the process will end with a Safe designation. In case it fails and reports an Unknown status, the
system is degraded to a high precision SMT solver, which conducts a more computationally
expensive search. This compound method is the best in terms of trade-off between logical
completeness and computational cost and it effectively fills the gaps in scalability that have been
observed in prior literature.

### 3.7 Strategy of development and implementation of model.

The model development plan will aim to study the connexion between complexity in the network
and checking practicability. The time needed to do formal verification has been known to
increase exponentially with the number of neurons. As a result, the implementation plan would
entail training both small Multi-layer Perceptrons and larger Convolutional Neural Networks, in
order to discover the Pareto frontier in which model accuracy is maximised and verification is
computationally manageable. The following are the implementation details:
∃x′￼∈𝒳, ∃j ≠c:f (x′￼)j ≥f (x′￼)c


<!-- Page 40 -->


- **a) Network Architectures: Each dataset is built into three different architectures. The Small**

architecture is a 3 -layer MLP; the Medium architecture is a generic CNN with two
convolutional layers; the Large architecture is a reduced -depth ResNet, which is meant
to push the existing solvers to their limits. ReLU activation functions are used in all
networks since Sigmoid or Tanh activation functions present non-linearities that are hard
to solve with current SMT solvers.

- **b) Training Regimens: There are two different training protocols used. Standard Training**

uses Cross- Entropy Loss and Stochastic Gradient Descent first to determine a baseline
model. Second, Adversarial Training uses the Projected Gradient Descent to generate a
Robust Model. The methodological option allows examining the hypothesis that
adversarially trained models are not empirically strong but also more open to formal
verification because of the smoother and more stable decision boundaries.

- **c) Verification Toolchain Integration Python is the main programming language, which is**

used to train the model with the help of PyTorch. The trained models are exported as
ONNX. The main verification engine is Marabou, which is connected with the help of
Python API. The experiments are coordinated by a central control script which loads each
model, executes through the test set, establishes the safety envelope of each image, calls
the solver and captures the result and execution time.

### 3.8 Metrics and Performance Measures of Evaluation.

In order to strictly assess the offered framework, certain quantitative measures are to be
established. Safety-critical systems require higher levels of standard accuracy and hence this
study uses specialised measures towards the literature on verification, which can offer a fine-
grained perception of reliability and the cost of computation. Critical indicators are Verified
Accuracy, that requires all locations inside the safety envelope to be correct, and Mean
Verification Time, that is used to evaluate scalability. Violation Rate is the major assessment
indicator that is applied to measure safety failures. This measure is the proportion of the inputs
that have a counter-example or adversarial attack in the given safety range. It is determined
through the formula below:


<!-- Page 41 -->


The percentage of Violation rate is represented as the variable V r in this equation. The
numerator is the number of inputs, which the solver has been able to find a counter-example, and
the denominator is the total number of inputs that the solver has worked on during the
experiment. The low Violation Rate is an indicator of a safer and stronger model. Besides the
Violation Rate, the study quantifies Empirical Robustness versus Certified Robustness Gap. This
measure is used to measure the discrepancy between the accuracy in a typical empirical attack
and the accuracy verified. A small gap is an indication that empirical testing is too weak and does
not take into account failure modes represented in formal verification and thus, substantiates the
hypothesis that formal verification provides a better guarantee of safety compared to traditional
testing.

### 3.9 Experimental Design and Testing Process.

The high-performance computing workstation is used to get experimental validation because the
computational bottlenecks would not affect the results. Hardware architecture Hardware
architecture includes a high-end graphics card to train the models and a high-core-count
processor to verify solvers because SMT solving is largely CPU-intensive and can be
parallelised. Linux is also chosen as the operating system to ensure compatibility with the C++
backends of the verification tools. The validation process has a rigorous protocol. A time limit is
imposed, formal verification can in theory be run infinitely on a difficult to verify property.
There is a hard constraint of 300 seconds per image, and in the event the solver does not get a
solution within this timeframe, the result is considered a Timeout- a standard practise in
verification competitions of the verification community to ensure that an evaluation is
terminated. Moreover, experiments are again reiterated with increasing perturbation magnitudes
to test limits of models. It is this stress-testing which describes the wear and tear on the safety
guarantees as the level of allowable noise escalates. Lastly, cross-validation of tools is done
Vr =
Nunsafe
Ntotal
× 100


<!-- Page 42 -->

which involves testing a subset of properties with two different tools; a mismatch of results
between two tools means that the checking software has a bug in it.

### 3.10 Research validity and Ethical considerations.

Even though the current research involves the use of computational simulations with no physical
contact with people, it still creates a big issue relating to the Ethics and validity in regards to the
Reliability of AI systems. One of the major threats to validity is the Reality Gap which can lead
to a system being falsely described as having been proved safe, when it has been tested only
against a mathematical abstraction and not against the complex and stochastic processes of the
real world. An example is the case of a numerically safe self-driving car controller, which
crashes even in the situation of a dirty camera lens, a situation not modelled as an abnormality
inside the mathematical constraints.
The dissertation will minimise this ethical hazard and make the research valid by clearly stating
that the Safety Certificate will only be used in the logical framework of the model with the
limited scope of its constraints but will not be a guarantee of physical safety. This is consistent
with the observation that verification is one of the defensive mechanisms, but not the totality of
safety assurance. Besides this, the paper also considers the issue of the correctness of the
implementation, mentioning that a flaw in both software libraries and the solver itself can nullify
the proofs. The study addresses this risk by using well-known open-source tools, which have
been audited by the community and, at the same time, acknowledges the presence of uncertainty.
In addition to further support the scientific validity of the obtained results, all the source code,
trained model weights and property files will be carefully documented and organised to enable
replication of the results. This kind of transparency is needed to instil trust in the framework of
verification itself.


<!-- Page 43 -->


# CHAPTER 4


## Results And Discussion


### 4.1 Experimental Configuration

This chapter exhibits the quantitative data of the formal verification of the SafetyCriticalNN
model. The experiment was constructed in a way that it measured the “Reality Gap” by
comparing the conventional classification accuracy of the model with its officially given
robustness.
Specific parameters that were used in the experiment include the following:
I.
Database: MNIST (Modified National Institute of Standards and Technology database).
II.
Architecture Model: 3-layer fully connected network  that uses the ReLU activation.
III. Checking Engine Marabou SMT Solver using the ONNX interface.
IV.
Safety Property: Local Robustness under the
norm perturbations.
V.
Perturbation Bound: Fixed at 0.1 (10% change in pixel intensity).
VI. Sample Size: N=10 randomly selected test images.
4.2. Detailed Verification Logs
The raw data that is generated by this research study consists of the discrete verification records
of each of the ten test samples. Unlike the aggregate accuracy measures that hide the personal
failures, Table 4.1 shows the granular image-by-image outcomes of the formal verification
process.
L∞


<!-- Page 44 -->

Table 4.1: Individual Sample Verification Records
Data Source: Experimental Logs (Figure 4.4)
Analysis of Table 4.1:
Bifurcation in model behaviour is suggested by the raw data. In 80 percent of samples (Status: \ \
UNSAT) the SMT solver demonstrated that the constraints were unsatisfiable, meaning that there
is no adversarial example at the bound of 0.1. But in the case of Sample4 and Sample5, the
solver gave a status of SAT (satisfiable).
S a m p l e
ID
T r u e
L a b e l
(y)
Predicted
Class (y^​)
Perturbation
(ϵ)
Verification
Result
S o l v e r
Status
Computation
Time (s)
Img 0
7
7
0.1

## Safe


## Unsat

0.01s
Img 1
2
2
0.1

## Safe


## Unsat

0.01s
Img 2
1
1
0.1

## Safe


## Unsat

0.01s
Img 3
0
0
0.1

## Safe


## Unsat

0.01s
Img 4
4
4
0.1

## Unsafe

S
A
T
(Counter-
E x a m p l e
Found)
0.01s
Img 5
1
1
0.1

## Unsafe

S
A
T
(Counter-
E x a m p l e
Found)
0.01s
Img 6
4
4
0.1

## Safe


## Unsat

0.00s
Img 7
9
9
0.1

## Safe


## Unsat

0.00s
Img 8
5
5
0.1

## Safe


## Unsat

0.00s
Img 9
9
9
0.1

## Safe


## Unsat

0.00s


<!-- Page 45 -->

More importantly, all samples had a calculation time of not more than 0.01 seconds. This small
latency means that even in the small, specialised networks, formal verification can be done in
real-time to cheque its safety hence proving the myth that formal methods are always too slow to
be deployed.

### 4.3 Aggregated Safety Metrics

In order to measure the existence of the Reality Gap, we aggregate the raw logs into the safety
performance metrics. Table 4.2 compares the performance of the model in standard conditions
and verified conditions.
Table 4.2: The "Reality Gap" (Accuracy vs. Robustness)
Analysis of Table 4.2:
The empirical data shows an essential 20 per cent variance which is herein referred to as the
Robustness Drop. Although traditional testing was successful on the ten tested samples with a
Metric
Definition
E x p e r i m e n t a l
Value
Implication
Total Samples (N) Count of images processed
10
Statistical basis for the
experiment.
S t a n d a r d
Accuracy
100.00% (10/10)
The model appears
perfect on standard tests.
V e r i f i e d
Robustness
80.00% (8/10)
The true safety margin is
significantly lower.
Violation Rate
(V_r)
20.00% (2/10)
1 i n 5 i n p u t s i s
potentially dangerous.
Robustness Drop
(Standard Acc - Verified
Rob)
-20.00%
T h e q u a n t i f i a b l e
measure of the "Reality
Gap."

correctly classified on
clean data
%
provably safe against
noise
%
ε = 0.1
of inputs with hidden
vulnerabilities
%


<!-- Page 46 -->

100% probability, formal verification revealed 20 percent of the tests were conditionally not safe.
The result of this exercise proves that normal accuracy is a sufficient yet not necessary measure
of safety. The Violation Rate that is reported to be 20.00 - percent is an indicator of the
underlying latent risk that would be instigated in production settings when formal verification is
not carried out.
Figure 4.2: Evidence of the 20% Violation Rate. The log output explicitly marks Image 4 and
Image 5 as "UNSAFE - Attack Found," corroborating the data in Table 4.1.

### 4.4 Adversarial Counter‑Example Analysis.

In order to understand the underlying reasons behind failures of the Samples 4 and 5 we have
taken out the specific counterexample vector produced by the SMT solver on Sample 4.


<!-- Page 47 -->

Figure 4.3: Visual Analysis of Sample 4 (Label: 4). Left: Original Input. Center: Calculated
Perturbation Vector ( ). Right: Adversarial Input (x + ).
Factual Observation of Figure 4.3:
I.
Perturbation Magnitude: The red/blue intensity used in the central heatmap shows that the
solver has utilised the maximum of the ε -bound. The perturbation is not uniform, but is
concentrated mostly along the vertical lines of the character 4.
II.
Semantic Retention: The hostile picture to the right has not lost all structural features of
the digit 4. Not a single stroke is left out, or an extraneous stroke added.
III. Classification Failure: In spite of this preservation in perception, the scores of the
confidence supplied by the model are also changed enough to cause a shift in the
predicted class. This substantiates the fact that the model uses brittle characteristics,
namely pixel texture-specific characteristics, to make its decisions, as opposed to robust
characteristics themselves, e.g. shape and geometry.
δ
δ


<!-- Page 48 -->


### 4.5 Discussion

The hypothesis that neural network displays a Reality Gap between test data performance and
worst-case reliability is supported by the experimental data.
I.
Weakness of Statistical Testing: The inability of the Statistical testing to identify the local
instability in Samples 4 and 5, despite being correctly identified using standard testing
(Table 4.1, column 3), and failing the test (Column 5) proves that the statistical tests are
not effective in detecting local instability. In a traditional test, one point x is tested,
contrasted with verification testing the whole ε -neighbourhood of x.
II.
Determinism of Failures: The unsafe eventualities were not random. The provided SMT
solver provided a deterministic proof (SAT), and a concrete counter-example, which
stated that safety breaches in neural networks are not glitches caused by probabilities but
geometric constraints of the learned function.
III. Validity of the Pipeline: Chapter 3 indicates that technical pipeline described in Chapter 3
was successful by the successful production of Table 4.1. The model was effectively
translated to ONNX (see Figure 4.3) and Marabou queries were run, successfully closing
the Implementation Gap.

### 4.6 Summary of Findings

The findings are conclusive:
I.
Safety Violation: The system had a failure rate of 20.00 per cent when formally
questioned.
II.
Gap Quantification: The Reality Gap of this model is exactly 20 percentage points (100
percentage accuracy -80 percentage robustness).
III. Operational Viability: Operational Viability: Operational Viability: There are few
verification times of less than 0.01s, making the computational overhead negligible in
small-scale safety-critical controllers, hence supporting the suggestion that these systems
should be obligatorily implemented in the high-risk environment.


<!-- Page 49 -->


# CHAPTER 5


## Summary, Conclusion And Recommendations


### 5.1 Introduction

The thesis sought to explore the strong discrepancy between the quality of performance as per
the expectations of deep learning models and their true reliability in safety-critical settings- a
phenomenon herein referred to as the Reality Gap. With the artificial intelligence becoming more
widely deployed in high-stakes systems, including autonomous vehicles and medical diagnostics,
a false emphasis on the metrics of statistical accuracy, e.g. test-set precision has become a
dangerous norm.
The main goal of this work was to create a formal verification pipeline which could give
mathematical guarantees of the safety of a neural network, thus closing the Implementation Gap
between the formal specification of neural network safety and the actual model weights.

### 5.2 Summary of Findings

The research procedure was to train a SafetyCriticalNN on MNIST and then translating the
trained model to the open-standard ONNX format and then extensively checking constraints with
the Marabou SMT solver.
Chapter 4 has provided the empirical results that result in three conclusive summaries:
I.
Existence of the Reality Gap
The experiment results proved that high accuracy does not mean high safety. Though, the
model scored 100% percent on the given test batch, formal verification showed that the
violation rate stood at 20.00% In this connection, an article in five so-called correct
classifications had latent, mathematically demonstrable weaknesses, which were
undiscovered by standard testing.


<!-- Page 50 -->

II.
Nature of Neural Fragility
The solver generated counter-examples (Figure 4.5) that failures are due to deterministic
and structural flaws in the decision boundary and not to random stochastic errors. A
perturbation of the image with a value of 0.1, but without modifying the semantic
meaning of the image, was enough to convert the classification of 4 to 9.
III. Verifiability Feasibility
The research revealed that the Implementation Gap can be pursued. The pipeline was able
to synthesize a PyTorch model, in logical form, without information loss. In addition,
having an average verification time of less than 0.01 seconds per image, such results
suggest that formal safety cheques are computational in small-scale, real-time control
loops.

### 5.3 Conclusion

According to the aims mentioned in Chapter 1 and the findings realised in Chapter 4, this thesis
comes to the following conclusions:
I.
Safety Does not require Standard Testing.
The deployment condition required is the metric of test-set accuracy which is not
sufficient. As much as it gives an average performance, it forgets that worst-case
behaviour exists. The use of accuracy as the sole metric of safety-critical AI is just like
testing the strength of a bridge with a test run over a bridge develops the structural load
capacity of the bridge.
II.
Formal Verification is Compulsory.
The 20 per cent violation rate of the apparently perfect model shows that formal
approaches are not optional theoretical gambles. They are the only mechanism that can
identify the unknown unknowns of logic of a neural network.
III. Getting the Pipeline Ready to Adopt.


<!-- Page 51 -->

This study has demonstrated through open standards like ONNX that formal verification
can be incorporated into modern machine-learning operations (MLOps) and it does not
require the engineer to write mathematical proofs by hand.


<!-- Page 52 -->


### 5.4 Contribution to Knowledge

In a certain manner, this work has a contribution to the topic of trustworthy AI, namely:
I.
Measurement of the Robustness Drop.
A tangible measure, which is the disparity between accuracy and confirmed safety was
presented. The 20% decrease measured serves as a baseline to be used by future
researchers who would want to compare the safety of dissimilar architectures.
II.
A Bridge Pipeline that can be replicated.
A bridge between training PyTorch and Marabou verification was reported. This technical
contribution reduces the barrier to entry in that practitioners can make use of formal
methods applied to their own models without necessarily having a strong background in
SMT solving.
III. Picture Evidence of the Black Box Flaw.
Visual counter-example generation gives empirical support to the claim that neural
networks have certain, geometric weaknesses the black-box nature of neural networks is
hiding. This result adds to the theoretical knowledge of the effectiveness of adversarial
attacks.

### 5.5 Recommendations

Considering the results, the industry practitioners, policymakers, and academic researchers
would be recommended as follows.
5.5.1 Industry and Policy recommendations.
I.
Embracing of FSCs.
The regulatory authorities (e.g., in the automotive or healthcare industries) are required to
establish that AI models must be provided with a formal certificate of safety. Instead of


<!-- Page 53 -->

reporting on the accuracy, such a certificate must include the ε -bound, in which the
model is demonstrated to be robust (e.g., “Verified Safe at ε 0.05 and below”).
II.
Zero Tolerance For Critical Loops
In sub systems that involve direct control of life-safety actuators (e.g., emergency
braking), the deployment standard must be comprised of 0 0 percentage violation rate.
When a model is not verifiable, one should substitute it by a verifiable simple controller,
even at the cost of a slight decrease in the average accuracy.
III. Standardization on ONNX
The industry pipelines and pipestyles must be modified to use ONNX as the standard
format, which will ensure all deployed models are audited by third-party verification
tools and will not be locked in to proprietary formats that cannot be verified.
5.5.2 Future Research recommendations.
I.
Deep Networks Scalability.
The main shortcoming of this study was that they used a small, three-layered network.
Further investigation is advised to focus on abstract interpretation methods to be able to
approximate verification of deep neural networks including ResNet 50 or Transformer,
where solving SMT becomes computationally infeasible.
II.
Verified Training (Training – in -the-Loop)
At the present time, verification is used as a post-hoc check. Further investigation ought
to centre in training the SMT solver as part of the loss function. In this way, this model
would be able to learn how to be verifiably smooth the boundaries of its decisions in a
way that would help alleviate fragile pockets that this research discovered.
III. Beyond Pixel Noise
In the real world, transformations that can be applied include rotation, variation of
lighting or atmospheric effects. As part of future work, the formal specification language


<!-- Page 54 -->

should be expanded to cheque that geometric and semantic robustness rather than pixel-
intensity robustness is satisfied.


<!-- Page 55 -->

References
Arunkumar Raju. (2025). Formal verification methods for safety - critical AI systems. https://
www.ilfattodigitale.it/formal-verification-methods-for-safety-critical-ai-systems/
Corsi, D., Marchesini, E., & Farinelli, A. (n.d.-a). Formal Verification of Neural Networks for
Safety-Critical Tasks in Deep Reinforcement Learning.
Corsi, D., Marchesini, E., Farinelli, A., & Fiorini, P. (2020). Formal Verification for Safe Deep
Reinforcement Learning in Trajectory Generation. https://www.franka.de/panda
Davidoff, A., Couder, J., & Ochoa, O. (2024). Supporting Formal Methods for Machine
Learning Verification in Urban Air Mobility.
Dickson Andrew. (2024). Limitations on Formal Verification for AI Safety What do we Mean by
Formal Verification for AI Safety? https://www.lesswrong.com/posts/
B2bg677TaS4cmDPzL/limitations-on-formal-verification-for-ai-safety
Dmitry Namiot, Eugene Ilyushin, & Ivan Chizhov. (2022). On a formal verification of machine
learning systems.
Elboher, Y. Y., Raviv, A., Weiss, Y. L., Cohen, O., Assa, R., Katz, G., & Kugler, H. (2024).
Formal Verification of Deep Neural Networks for Object Detection. http://arxiv.org/abs/
2407.01295
Guidotti, D. (2022). Verification of Neural Networks for Safety and Security-critical Domains.
http://ceur-ws.org
Huang, X. (2020). Safety and Reliability of Deep Learning; Safety and Reliability of Deep
Learning.
Huang, X., Kroening, D., Ruan, W., Sharp, J., Sun, Y., Thamo, E., Wu, M., & Yi, X. (2020). A
survey of safety and trustworthiness of deep neural networks: Verification, testing,
adversarial attack and defence, and interpretability. In Computer Science Review (Vol. 37).
Elsevier Ireland Ltd. https://doi.org/10.1016/j.cosrev.2020.100270


<!-- Page 56 -->

Khlaaf, H., & Ryan, P. (2020). 2.3.3-Verification of the learned model Practical guidance-cross-
domain and automotive.
Krichen, M. (2024). Exploring the Feasibility of Formal Methods in Machine Learning and
Artificial Intelligence.
Larsen, K., Legay, A., Nolte, G., Schlüter, M., Stoelinga, M., & Steffen, B. (2022). Formal
Methods Meet Machine Learning (F3ML). Lecture Notes in Computer Science (Including
Subseries Lecture Notes in Artificial Intelligence and Lecture Notes in Bioinformatics),
13703 LNCS, 393–405. https://doi.org/10.1007/978-3-031-19759-8_24
Le, T., Shefin, R., Gupta, D., Le, T., & Alqahtani, S. (2025). Verification-Guided Falsification for
Safe RL via Explainable Abstraction and Risk-Aware Exploration. http://arxiv.org/abs/
2506.03469
Liang, W., & Taofeek, A. (2024). Formal Methods and Verification Techniques for Secure and
Reliable AI. https://www.researchgate.net/publication/389097700
Maity, P. (2024, February 22). Neural Networks Verification: Perspectives from Formal Method.
ACM International Conference Proceeding Series. https://doi.org/
10.1145/3641399.3641445
Schmidt, J. M. (n.d.-a). Formal Verification of Causal Reinforcement Learning Controllers;
Formal Verification of Causal Reinforcement Learning Controllers; Formell verifiering av
kontroller för kausal förstärkningsinlärning.
Srivastava, M. (2023). Formal Verification of Machine Learning Models for Safety-Critical
Applications: A Comprehensive Survey.
Viot, A., Lussier, B., Schön, W., Tacchella, A., & Géronimi, S. (2022). New threat on formal
verification for neural networks: Example and fault tolerance. IFAC-PapersOnLine, 55(6),
623–630. https://doi.org/10.1016/j.ifacol.2022.07.197


<!-- Page 57 -->

Zhang, J., & Li, J. (2020a). Testing and verification of neural-network-based safety-critical
control software: A systematic literature review. In Information and Software Technology
(Vol. 123). Elsevier B.V. https://doi.org/10.1016/j.infsof.2020.106296
Zhang, Y. (2021). Research Statement: Formal Methods to Ensure Trustworthiness in Deep
Learning. https://pages.cs.wisc.edu/~yuhaoz/
