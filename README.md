# Conditional DCGAN for MNIST (PyTorch)

This repository contains a PyTorch implementation of a **Conditional Deep Convolutional Generative Adversarial Network (cDCGAN)** built to generate handwritten digits from the MNIST dataset.

Unlike a standard GAN, this model allows you to **specify which digit (0–9)** you want the generator to create.  
While the generator produces visually realistic digits, it **occasionally confuses classes** (e.g., generates a “7” when conditioned on “6”), highlighting opportunities to improve conditioning strength.

---

## Description

This project demonstrates how to modify a standard DCGAN into a **conditional** version by injecting class-label information into both the **Generator** and **Discriminator**.

* **Generator ($G$)** – Combines random noise with a learned embedding of the digit label and upscales it into a 28×28 image.  
* **Discriminator ($D$)** – Evaluates whether an (image, label) pair is real (from MNIST) or fake (from the generator).

Both components use `nn.Embedding` layers to transform labels into dense, learnable representations.

---

## Key Features

- **Conditional Generation:** Generate digits based on input labels (0–9).  
  *(Note: Some digits may visually resemble neighboring classes due to imperfect conditioning.)*
- **PyTorch Implementation:** Clean, modular design using `nn.Module` and `nn.Sequential`.
- **Accelerate Integration:** Utilizes Hugging Face `accelerate` for automatic device management (CPU/GPU/MPS) and mixed precision.
- **Single-Batch Overfit Test:** Verify architecture correctness before full training.
- **Clear Architecture:**
  - `ConditionalDCGenerator`
  - `ConditionalDCDiscriminator`
  - `train_generator`, `train_discriminator`, and `train_gan` loops
  - `generate_conditional_images()` for visualization

---

## Requirements

Developed in a Jupyter Notebook using:

```bash
pip install torch torchvision accelerate matplotlib
````

---

## How to Run

1. **Clone the repository:**

   ```bash
   git clone https://github.com/PurveshGhedia/Conditional-GAN-MNIST.git
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook:**

   ```bash
   jupyter notebook conditional-dcgan.ipynb
   ```

4. **Train the model:**
   Execute the cells sequentially. Training progress will show discriminator and generator losses per epoch.

5. **Generate conditional samples:**

   ```python
   # Generate images for a specific digit
   generate_conditional_images(generator, 7, accelerator.device, num_images=16)
   ```

---

## Results & Observations

* The model **learns MNIST digit structure** well and produces smooth, realistic images.
* **Conditional control works partially:** The generator often creates the right digit but sometimes mixes nearby classes (e.g., 6↔7, 3↔8).
* Training stability and diversity are solid — no major mode collapse observed.

### Possible reasons for label mismatch:

* Low `embedding_dimension` (10 may be too small).
* Discriminator conditioning may not dominate during training.
* Lack of explicit class-consistency loss (unlike ACGAN).

### Potential improvements:

* Increase `embedding_dimension` (e.g., 50–100).
* Add auxiliary classification loss (ACGAN approach).
* Experiment with projection discriminator architecture.
* Tune learning rates and batch size for stronger label separation.

---

## Example Outputs

* **Generated “9”s:**
![Generated 9s](final_images/generated_9.png)

* **Generated “6”s:**
 ![Generated 9s](final_images/generated_6.png)

 *(Some digits may slightly resemble nearby classes.)*

---

## Known Issues & Next Steps

| Issue                     | Description                                   | Potential Fix                      |
| ------------------------- | --------------------------------------------- | ---------------------------------- |
| Label confusion           | Occasionally generates incorrect digit class  | Larger embedding or auxiliary loss |
| Conditioning imbalance    | Discriminator may not use label info strongly | Add projection-based conditioning  |
| Small embedding dimension | 10D may not capture class diversity           | Try 50D–100D embeddings            |

---

### Summary

This project successfully implements a **Conditional DCGAN** that can generate MNIST-style digits conditioned on labels.
While conditioning fidelity isn’t perfect, it demonstrates the **complete cDCGAN workflow** — from architecture design and label embedding to image generation and evaluation.
