# CBM Decoder Configuration Files

This directory contains configuration files for training different types of decoders in the Concept Bottleneck Model (CBM).

## Available Decoder Configurations

### 1. **Context-Aware Decoder** (Recommended)
**File**: `cbm_decoder_context_aware.yml`

**Description**: Linear decoder with basin-specific parameter modulation using static features.

**Characteristics**:
- Uses static basin features (climate, geology, topography) to condition the linear transformation
- Maintains interpretability (linear in concepts)
- Adapts to basin-specific hydrological behavior
- **Target Performance**: NSE ≥ 0.80

**When to use**: Best balance between interpretability and fidelity. Recommended for most use cases.

**Usage**:
```bash
python src/scripts/cbm_04_train_decoder.py --config config/cbm_decoder_context_aware.yml
```

---

### 2. **MLP Decoder**
**File**: `cbm_decoder_mlp.yml`

**Description**: Multi-layer perceptron decoder with hidden layers.

**Characteristics**:
- Non-linear transformation: concepts → hidden layers → streamflow
- Highest fidelity (NSE ≈ 0.84)
- Less interpretable due to non-linear transformations
- 128 → 64 → 32 → 1 architecture

**When to use**: When maximum fidelity is needed and interpretability is less critical.

**Usage**:
```bash
python src/scripts/cbm_04_train_decoder.py --config config/cbm_decoder_mlp.yml
```

---

### 3. **Linear Decoder**
**File**: `cbm_decoder_linear.yml`

**Description**: Simple linear transformation from concepts to streamflow.

**Characteristics**:
- Direct linear mapping: y = Wc + b
- Most interpretable (can directly inspect concept weights)
- Lowest fidelity (NSE ≈ 0.68)
- Useful for baseline comparisons

**When to use**: For maximum interpretability or as a baseline to compare against more complex decoders.

**Usage**:
```bash
python src/scripts/cbm_04_train_decoder.py --config config/cbm_decoder_linear.yml
```

---

## Configuration Structure

Each configuration file contains:

### Data Paths
```yaml
data:
  run_dir: "/path/to/cbm/run"
  encoder_checkpoint: "concept_encoder/best_model.pt"
  encoder_config: "concept_encoder/encoder_config.json"
  train_data: "cbm_decoder_train.npz"
  val_data: "cbm_decoder_val.npz"
  test_data: "cbm_decoder_test.npz"
  output_dir: "decoder_output_directory"
```

### Model Architecture
Decoder-specific parameters defined under `model` section.

### Training Parameters
```yaml
training:
  batch_size: 256
  n_epochs: 50
  learning_rate: 0.001
  weight_decay: 0.0001
  optimizer: "adam"
```

### Learning Rate Scheduler
```yaml
scheduler:
  type: "cosine"  # cosine, step, plateau, or none
  T_max: 50
  eta_min: 0.000001
```

### Early Stopping
```yaml
early_stopping:
  enabled: true
  patience: 15
  mode: "max"  # Maximize NSE
```

---

## Customization

To create a custom configuration:

1. Copy one of the existing config files
2. Modify the `run_dir` to point to your data
3. Adjust model architecture parameters as needed
4. Tune training hyperparameters for your dataset

---

## Performance Comparison

| Decoder Type | NSE | Interpretability | Parameters |
|--------------|-----|------------------|------------|
| Linear | ~0.68 | ⭐⭐⭐⭐⭐ | ~7 |
| Context-Aware | ~0.80 (target) | ⭐⭐⭐⭐ | ~10K-20K |
| MLP | ~0.84 | ⭐⭐ | ~25K |

---

## Prerequisites

Before training any decoder, ensure you have:

1. Trained concept encoder
2. Prepared decoder dataset with static features (for context-aware):
   ```bash
   python src/scripts/cbm_02_prepare_data.py --mode decoder
   ```

---

## Legacy Files

- `cbm_decoder_OLD.yml`: Original unified config (deprecated)
