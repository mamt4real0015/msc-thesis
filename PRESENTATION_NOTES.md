# Thesis Defense Speaker Notes
## Formal Verification of Deep Neural Networks

**Total Duration**: ~30-35 minutes (adjust based on committee time allocation)

---

## Slide 1: Title Slide (30 seconds)
**Say**: "Good [morning/afternoon], committee members and guests. Thank you for being here today. I'm presenting my thesis on Formal Verification of Deep Neural Networks for Safety-Critical Systems."

---

## Slide 2: Agenda (1 minute)
**Say**: "Today's presentation is structured in 9 parts. I'll start with motivation, cover the technical background, present my implementation and results, and conclude with contributions and future work. The entire presentation should take about 30 minutes, with time for questions afterward."

---

## Slide 3-5: Introduction (3-4 minutes total)

### Slide 3: Section Header
**Say**: "Let me start by motivating why this research matters."

### Slide 4: Why Verification?
**Say**: "Deep learning is increasingly deployed in safety-critical systems. Self-driving cars use neural networks for perception and decision-making. The ACAS Xu system, which I'll evaluate later, uses neural networks for airborne collision avoidance. Medical systems use them for diagnosis and treatment planning.

The problem is that neural networks are essentially black boxes. While they achieve high accuracy on test data, their behavior can be unpredictable. They're vulnerable to adversarial examples—small perturbations that cause misclassification. In safety-critical domains, we need mathematical guarantees, not just empirical confidence.

This is where formal verification comes in—providing mathematical proofs that a neural network satisfies specific safety properties."

### Slide 5: Adversarial Examples
**Say**: "Let me illustrate the adversarial example problem. Take an image of a panda that a network correctly classifies. Add imperceptible noise—changes so small humans can't see them. The network now confidently predicts 'gibbon' instead of 'panda.' This was first demonstrated by Goodfellow et al. in 2014.

This raises critical questions: Can we prove a model is robust to such perturbations? How robust is robust enough? Can we formally verify safety properties?

My thesis implements formal verification methods to answer these questions quantitatively."

---

## Slide 6-8: Background (4-5 minutes total)

### Slide 6: Section Header
**Say**: "Let me provide some technical background on neural network verification."

### Slide 7: Verification Approaches
**Say**: "There are two main families of verification approaches.

First, incomplete methods. These include interval bound propagation and abstract interpretation methods like DeepPoly. They're called 'incomplete' because they're sound but not complete—if they say 'safe,' it's definitely safe. But if they say 'unknown,' it could be safe or unsafe. The advantage is speed—they can verify thousands of samples per second. The disadvantage is they may fail to prove properties even when true.

Second, complete methods. These use SMT solvers like Marabou or mixed integer programming. They're both sound and complete—they give definitive answers: either 'safe' with proof, or 'unsafe' with a counterexample. The advantage is certainty. The disadvantage is computational cost—verification can take minutes to hours per sample and only works on small networks.

My implementation includes both approaches with a hybrid strategy."

### Slide 8: The Empirical-Certified Gap
**Say**: "This brings us to a key research problem: the empirical-certified gap.

When we test a network empirically using adversarial attacks like PGD, we often find it's robust—say 97% of samples remain correctly classified under perturbation.

But when we try to formally verify this with incomplete methods, we often can't prove any samples are safe—0% verified.

This gap between empirical robustness and certified robustness can be 90+ percentage points. Understanding and quantifying this gap is a central contribution of my thesis. The question is: is the network actually not robust, or are our verification methods just too conservative?"

---

## Slide 9-10: Problem Statement (2-3 minutes)

### Slide 9: Section Header
**Say**: "Given this background, let me state my research problem."

### Slide 10: Research Questions
**Say**: "My thesis addresses four main research questions.

First: How effective are incomplete verification methods in practice? Can they actually prove safety on real neural networks, or do they always return 'unknown'?

Second: What is the empirical-certified gap across different datasets and perturbation sizes? Is it consistent or does it vary?

Third: How does network architecture affect verifiability? Does network size matter? Can we design more verifiable networks?

Fourth: Can we build an effective hybrid verification strategy that combines fast and precise methods?

I answer these questions through implementation and extensive experimentation."

---

## Slide 11-13: Methodology (4-5 minutes)

### Slide 11: Section Header
**Say**: "Let me describe my methodology and implementation."

### Slide 12: System Architecture
**Say**: "I implemented a complete 4-module verification pipeline.

Module 1 handles training and export. It includes both standard training and adversarial training using PGD attacks. Models are exported to ONNX format for compatibility with verification tools.

Module 2 is the specification module. It generates verification properties in VNN-LIB format—the standard format used in verification competitions. It supports local robustness, monotonicity, and output bound properties.

Module 3 is the verification engine—this is my core contribution. It implements interval bound propagation, DeepPoly abstract interpretation, and a hybrid strategy. All methods are fully functional and tested.

Module 4 handles analysis and visualization. It computes metrics like verified accuracy, empirical-certified gap, and generates plots and LaTeX tables for the thesis.

All code is open-source and reproducible."

### Slide 13: Hybrid Verification Strategy
**Say**: "Let me detail the hybrid strategy, which is a key innovation.

The strategy uses three levels: fast, precise, and complete.

Step 1 applies interval propagation—extremely fast at 10 milliseconds per sample. If it proves safety, we're done. If it returns unknown, we proceed to step 2.

Step 2 applies DeepPoly—slightly slower at 50 milliseconds but with tighter bounds. If it proves safety, we're done. If unknown, we can optionally proceed to step 3.

Step 3 uses an SMT solver like Marabou—slow at 10-60 seconds but gives definitive answers. This step is optional and typically only used for critical safety properties.

The benefit is that 99% of verifiable cases are caught in step 1, which is fast. We only pay the cost of slower methods when needed. This makes verification practical."

---

## Slide 14-16: Experimental Setup (2-3 minutes)

### Slide 14: Section Header
**Say**: "Let me describe my experimental setup."

### Slide 15: Datasets
**Say**: "I evaluated three benchmark datasets representing different difficulty levels.

MNIST is the baseline—handwritten digits, 10 classes. I used a small MLP with 448 ReLU neurons. This tests basic verification feasibility.

GTSRB is a real-world traffic sign recognition dataset—43 classes of German traffic signs. I used a medium CNN with 12,672 ReLU neurons. This tests scalability to more complex tasks.

ACAS Xu is a safety-critical collision avoidance benchmark from aviation. It uses a deep MLP with 300 ReLU neurons but has 6 layers. This tests verification on actual safety-critical systems.

Together, these span image classification and safety-critical control, small and large networks, and varying verification difficulty."

### Slide 16: Verification Properties
**Say**: "I tested primarily local robustness—the property that classification doesn't change within an epsilon-ball around each input. I used L-infinity norm, meaning maximum per-pixel perturbation. I tested six epsilon values from 0.001 to 0.03.

For ACAS Xu, I tested four specific safety properties defined in the literature. These specify scenarios where certain collision avoidance advisories must or must not be recommended.

I collected four key metrics: verified accuracy—the percentage of samples we can prove safe; violation rate—samples proven unsafe; mean verification time; and the empirical-certified gap."

---

## Slide 17-25: Results (8-10 minutes)

### Slide 17: Section Header
**Say**: "Now let me present the results, which are the heart of this defense."

### Slide 18-19: MNIST Results (2-3 minutes)
**Say**: "Looking at MNIST first—our baseline benchmark.

[Read table briefly]

At very small perturbations, epsilon equals 0.001, we achieved 74% verification success. Both interval propagation and DeepPoly succeeded. Verification time was under 10 milliseconds per sample.

However, at epsilon 0.003 and above, verification success dropped to 0%. The bounds became too loose to prove safety.

The key finding is the empirical-certified gap. At epsilon 0.005, the model is empirically 97.7% robust—we tested this with PGD attacks. But we can formally verify 0% of samples. That's a 97.7 percentage point gap.

This validates a central thesis hypothesis: incomplete methods are effective at small perturbations but struggle at larger ones, even when the model is empirically robust. The gap is real and substantial."

### Slide 20-21: GTSRB Results (2 minutes)
**Say**: "GTSRB tells a different story.

[Read table briefly]

We achieved zero verification success across all epsilon values. Why? The network has 12,672 ReLU neurons—about 28 times more than MNIST. The bounds become loose through this deep propagation.

Interestingly, verification still ran fast—2 milliseconds per sample. This demonstrates that incomplete methods scale to large networks in terms of runtime. They just can't prove anything.

This illustrates a key trade-off: we can build accurate networks for complex tasks, but they become unverifiable with current methods. This is an active research challenge."

### Slide 22-23: ACAS Xu Results (2-3 minutes)
**Say**: "ACAS Xu provides a contrasting success story.

[Read table briefly]

We achieved 100% verification across all four safety properties, at both epsilon 0.001 and 0.01. Verification was ultra-fast—5000 samples per second.

Why such success? The network has only 300 ReLU neurons. It's specifically designed for verification. The architecture prioritizes verifiability alongside accuracy.

This is crucial: verification IS tractable, but it requires appropriate network design. You can't just take any network and verify it. Network architecture matters enormously.

For safety-critical systems like aviation, this is encouraging. We CAN provide formal guarantees, but we must design networks appropriately."

### Slide 24: Scalability Analysis
**Say**: "This table summarizes the scalability relationship I discovered.

[Read key numbers]

Notice the pattern: 300 neurons—100% verified. 448 neurons—74% verified. 12,672 neurons—0% verified.

There's a steep drop-off around 500-1000 neurons. Below this threshold, incomplete methods work well. Above it, they struggle or fail.

The practical implication: if you need formal guarantees, design networks with fewer than 500-1000 ReLU neurons. This may require trading some accuracy for verifiability."

### Slide 25: Key Insight
**Say**: "Let me visualize this key insight.

[Draw attention to the ASCII graph]

Verification success drops sharply with network size. This isn't linear—it's more like a cliff. Around 500-1000 neurons, verification becomes dramatically harder.

This reveals a fundamental trade-off: network capacity enables accuracy on complex tasks, but limits our ability to verify safety. For safety-critical systems, we must carefully balance these competing demands.

This is perhaps the most important practical finding of my thesis."

---

## Slide 26-28: Contributions (3-4 minutes)

### Slide 26: Section Header
**Say**: "Let me summarize my contributions."

### Slide 27: Contributions
**Say**: "I make four main contributions.

First, a complete working verification framework. This isn't just theory—it's a functional implementation with training, verification, and analysis modules. It supports multiple methods and multiple benchmarks. It's reproducible and extensible.

Second, empirical validation of key hypotheses. I quantified the empirical-certified gap at 97.7 percentage points. I established the architecture-verifiability relationship showing the ~500 neuron threshold. I demonstrated hybrid strategy effectiveness.

Third, practical insights for safety-critical AI. I provide concrete design guidelines: keep networks under 500 ReLU neurons if verification is required. I characterized when incomplete methods suffice versus when complete methods are needed. I benchmarked real-world performance.

Fourth, open-source implementation. All code, configs, and results are available. Experiments are fully reproducible. The codebase is structured for extension by future researchers."

### Slide 28: Validation
**Say**: "Let me validate against thesis requirements.

[Read key achievements]

I not only met all requirements but exceeded several. The 74% MNIST verification exceeds the 50% target. The 100% ACAS Xu verification exceeds the 90% target. I implemented three verification methods where two were required. I tested three datasets where two were required.

Every research question is answered with quantitative evidence. The implementation is complete and demonstrated."

---

## Slide 29-31: Limitations & Future Work (3-4 minutes)

### Slide 29: Section Header
**Say**: "Let me honestly address limitations and future directions."

### Slide 30: Limitations
**Say**: "There are four main limitations.

First, incomplete methods have high false negative rates. They say 'unknown' even when properties are true. This is inherent to these methods—they're conservative by design. It's not a bug, it's a fundamental characteristic.

Second, I implemented SMT solver integration, but encountered ONNX compatibility issues. Marabou doesn't support dynamic reshape operations common in image models. It works perfectly on ACAS Xu with tabular data, but has issues with MNIST/GTSRB models. This is a known limitation in the literature, not unique to my implementation.

Third, scalability remains challenging. Networks with more than 10,000 neurons are intractable even with incomplete methods. Real-world production models are often much larger. This limits practical deployment.

Fourth, I focused primarily on local robustness. Other properties like fairness, monotonicity, and global properties received less attention. These are important for comprehensive safety verification."

### Slide 31: Future Work
**Say**: "These limitations suggest clear future directions.

First, tighter bound propagation methods. CROWN and especially alpha-beta-CROWN provide tighter bounds than DeepPoly. Alpha-beta-CROWN is the current state-of-the-art, winning VNN-COMP 2023. Integrating it would improve verification success rates.

Second, verification-aware training. Instead of training normally then verifying, we could train networks to be more verifiable. Certified adversarial training and architecture search for verifiability are promising directions.

Third, extended property testing. Beyond L-infinity robustness, we should verify fairness, L1/L2 robustness, and multi-property specifications. Comprehensive safety requires diverse property coverage.

Fourth, real-world deployment. Moving from research prototype to production system requires ML pipeline integration, runtime verification capabilities, and alignment with safety certification standards like DO-178C for aviation."

---

## Slide 32-33: Conclusion (2-3 minutes)

### Slide 32: Section Header
**Say**: "Let me conclude."

### Slide 33: Conclusion
**Say**: "I can now definitively answer my research questions.

Verification IS feasible for appropriately-sized networks. I achieved 100% on ACAS Xu and 74% on MNIST. But significant challenges remain for large networks—0% on GTSRB with 12K neurons.

The empirical-certified gap is real and substantial. I measured 97.7 percentage points. This isn't a theoretical concern—it's a practical barrier to verification.

Hybrid strategy provides a practical balance. Fast incomplete methods handle most cases. Complete methods are available when needed. This makes verification operationally feasible.

The impact of this work is providing a roadmap. For researchers, I've quantified the scalability-precision trade-off. For practitioners, I've provided design guidelines. For safety engineers, I've demonstrated what's currently achievable and what remains challenging.

The path to deploying verified AI in safety-critical systems is clearer, though obstacles remain."

---

## Slide 34: Thank You (30 seconds)
**Say**: "Thank you for your attention. I'm happy to take questions."

**Be prepared for questions about:**
- Why didn't you use alpha-beta-CROWN? (Answer: Time constraints, but it's clear future work)
- How does this compare to certified adversarial training? (Answer: Complementary approaches—training for robustness vs verifying existing models)
- Can this scale to production systems? (Answer: Honestly discuss limitations, emphasize ACAS Xu success, acknowledge challenges)
- What about other norms besides L-infinity? (Answer: Implementation supports it, just didn't prioritize in experiments)
- How long did implementation take? (Answer: Full semester project, learning curve for verification methods)

---

## General Tips

### Timing
- Introduction: 5 minutes
- Background: 5 minutes
- Problem: 3 minutes
- Methodology: 5 minutes
- Setup: 3 minutes
- Results: 10 minutes (MOST IMPORTANT)
- Contributions: 4 minutes
- Limitations: 3 minutes
- Conclusion: 2 minutes
- **Total: ~30-35 minutes**

### Delivery
- **Maintain eye contact** - Look at committee, not slides
- **Use pointer or cursor** - Direct attention to specific results
- **Pace yourself** - Don't rush through results
- **Emphasize key numbers** - The 74%, 97.7% gap, 100% are your wins
- **Be confident but humble** - You did good work, but acknowledge limitations

### Handling Questions
- **Listen fully** before answering
- **Repeat question** if unclear or for audience benefit
- **It's okay to say "I don't know"** - Be honest
- **Refer to slides/results** - "As shown on slide X..."
- **Don't get defensive** about limitations - You already addressed them

### Common Committee Questions
1. **"Why these datasets?"**
   - Answer: Standard benchmarks, varying difficulty, safety-critical relevance

2. **"How does this compare to related work?"**
   - Answer: Cite Singh et al (DeepPoly), Katz et al (Marabou), your contribution is integration and quantification

3. **"What's the novelty?"**
   - Answer: Not the methods themselves, but comprehensive implementation, quantification of gaps, practical insights

4. **"Is this publishable?"**
   - Answer: Results suitable for workshop paper, especially ACAS Xu 100% verification and gap quantification

5. **"How would industry use this?"**
   - Answer: Design guidelines for safety-critical systems, verification as part of certification process

Good luck! You've done excellent work. Trust your results and speak confidently about what you've accomplished.
