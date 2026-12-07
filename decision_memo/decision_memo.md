## Framing the problem
In this problem we have a chronically diseased organ, which detoriates overtime. We record it's state at any time via three medical-views: imaging, blood-test markers and clinical note. Modelling the state of disease as some kind of vector, we derive three other vectors from it, provided these other vectors have noise injected at them and it's impossible to exactly determine the disease state completely. We are given those derivative vectors and have classify them into:
1. Agree with each other to consistent estimate of the disease state
2. Don't agree with each other due to:
    - disease state has changed and some view are lagging
    - there is error in some view 

## Prognisis and Disease Selection
After brief research, I arrived at Chronic Kidney Disease. In this disease glomerular and tubules in each filtering unit of kidney suffer damage due to various factors (blood pressure on capilaries, drugs, diabetes, etc) and die. This triggers other cells to overwork to compensate for the loss functionality due to the dead cells, which further cascades into damage into these live cells. Overtime, more and more filtering cells die, till kidney loses it's functionality, medically termed as "kidney failure".


## Forming the World
I modeled each nephron as an object **Nephron**. It has two members, **working** and **integrity**.
**working** refers the factor by which the nephron is overworking to compensate for the dead ones. It's value is incremented as more nephrons die and capped at 1.5. **integrity** refers the health of the nephron, the less it is, the more likely the nephron is to die.
Constant **k** decides how fast the nephron will detoriate. **k** value can be tuned to imply risk factors which actually accelerate the nephron damages, namely hypertension, diabetes, drugs or other genetic factors.

**Kidney** object aggregates the **Nephrons**, fixed to 1000. On each `update()` call, it updates it's state as if it was getting detoriated as the disease progressed. The values of **k** should lie between 0.1 (much slower declination) to 2.5 (faster declination). Values outside the range and the kidney declines either too fast or too slow. The values were tuned to 200 episodes.

Each episodes captures snapshot of **Kidney** object. We have 4 blood markers:
- eGFR
- hemoglobin count
- fgf23
- uacr

The getter for these markers in the Kidney class mimic the true measurements of those values, with some noise. There is a separate function that returns list of marker values for each kidney state in the episode, that adds further noise to mimic the inaccuracies and imprecision in real measurements.

The value ranges were referenced from external source.

## Methodology

### Model
We approximate a function that maps the three views into one of the 3 classes.
- 0: The views agree with each other.
- 1: The views don't aggree with each other because the disease has changed.
- 2: The views don't aggree with each other because one of the views are wrong.


We create a multimodal system, that takes the image, the blood markers and the llm generated clinical letters as input, and classifies them into three classes.

We use a small CNN model that takes image as input, mlp to take the blood-markers and pretrained BERT that takes the clinical letter as input. Each of these components individually outputs 4-dim vector. Then these vectors are concatanated and passed through another fcc layer to output 3 dim vector. The soft-max function is applied over the vector. Multiclass cross-entropy loss is the objective to minimize.

### Dataset generation
We run simulation to generate episodes. Basically an episode is a sequence of kidney states in a chronic-kidney disease. Progressively, the kidney detoriates in the sequence. The rate at which the kidney detoriates is controlled by varying the parameter *k1*. 

For each episode, we pick any 5 visits such that none of the visits overlap with any of the other visits. We generate equal number of examples of each of the class. To pick 5 visits, we randomly select 5 kidney states from the given episode.

- **Class 0** : We assume kidney states to be characterized by the percentage of alive nephrons. We assume any to kidney states won't be different, if the different in their states is less than 10%. We pair each pick with another kidney-state, such that this difference is less than 10%.
- **Class 1**: We do opposite of class 0, now we pair each pick with kidney state such that state-difference is greater than 10%.
- **Class 2**: We pick in the same manner as class 0, but we randomly corrupt any one of the views. We corrupt any one view (not more), and we pick the view to be corrupted randomly, with equal probability.
    - randomly increment one of the blood markers
    - inject noise to the kidney image
    - feed the llm with wrong information while generating the clinical letter

**About Clinical Letter**: We maintain a *running_clinical-letter*. Basically, we assume the visits to be sequential, so the *running_clinical_letter* carries from each view. We do this to mimic the real work where the clinical letters are from other medical professionals when handing over the patient, and which also provides information about the past of the patient's disease progression. We don't corrupt this letter, regardless if any of the markers were corrupted. We provide the LLM with following things in its context while generating a clinical letter.
- running clinical letter
- patient experience
- blood markers
- image (it's average brightness)

Patient experience is also generated by llm, which is given the information about the real state of kidney. It also might be corrupted, if it's clinical letter to be corrupted.

We generate 600 examples for each class, with about 1800 example to train.
We also generate 300 additional examples for reporting test metrics.

### Checking system
Our final checking system consists of the above trained mulimodal model, and an NLI model. NLI model, takes two inputs:
- Premise: Blood markers
- Hypothesis: The clinical letter sentence

We translate the four blood markers procedurally to four simple sentences just reporting the values (no llm involved). For each sentence in the clincal letter, we compute average score for *contradiction*, *entailment* and *neutral* for each of 4 premise sentences and return it.

The trained multimodal outputs 0, 1 or 2 as the classified class and they are interpreted accordingly.


## Results and Discussions
In the test set the model report 65% accuracy. Validation loss was at around 0.6622. Observing the confusion matrix, the model seems to able to correctly classify if the views lagged to each other more than other classes. 

The model fails more miserably at the later stages of disease. While generating data, clinical letters rely on previous clinical letters. While randomly testing the model, this also might be the key reason why the responses are not expected.

The training data's clinical letter are llm generated. We have not verified truly if the generated letters are what we need in the examples.

