# TurnkeyML Installation Guide

The following describes how to install TurnkeyML.

## Operating System Requirements

TurnkeyML supports Python 3.11 and 3.12. It is tested on the GitHub Actions
`ubuntu-latest` and `windows-latest` runners and is expected to work on other
recent Linux distributions.

## Installing TurnkeyML

### Step 1: Miniconda environment setup

We recommend installing TurnkeyML in a [Miniconda](https://docs.conda.io/en/latest/miniconda.html) environment. Any other Python 3.11 or 3.12 virtual environment, such as one created with `python -m venv`, works as well.

If you are installing TurnkeyML on **Linux**, simply run the command below:
```
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

If you are installing TurnkeyML on **Windows**, manually download and install [Miniconda3 for Windows 64-bit](https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe). Please note that PowerShell is recommended when using miniconda on Windows.

Then create and activate a virtual environment like this:

```
conda create -n tkml python=3.11
conda activate tkml
```

### Step 2: Installing TurnkeyML

Install the latest release from PyPI:

```
python -m pip install turnkeyml
```

To work on TurnkeyML itself, install it from a source checkout in editable mode instead:

```
git clone https://github.com/onnx/turnkeyml.git
python -m pip install -e turnkeyml
```

You are now done installing TurnkeyML! 

If you are planning to use the `turnkey` tools with the TurnkeyML models or Slurm please see the corresponding sections below.

## Dependency compatibility

TurnkeyML and the devices plugin support NumPy 1.26.4 and NumPy 2.x. The
minimum versions of PyTorch, ONNX, ONNX Runtime, pandas, and Matplotlib are
tested together in CI with both NumPy versions; their constraints are in
[`test/constraints/numerical-min.txt`](../test/constraints/numerical-min.txt).
The regular Windows and Linux jobs use the newest compatible dependencies
on Python 3.11 and 3.12. Optional model libraries in those jobs retain their
separate test constraints.

The devices plugin currently requires PyTorch below 2.16 because its pinned
`timm==0.9.10` dependency uses `torch.jit.script`. This restriction does not
apply to the core TurnkeyML package.

Hugging Face Hub is not a direct dependency of TurnkeyML. Model libraries
such as Transformers and timm install the Hub versions they require. TurnkeyML
does not impose the former `huggingface-hub==0.30.2` pin.

## TurnkeyML Models Requirements

The TurnkeyML models are installed with the `turnkeyml` package. The guides refer to their location as `models/`. In a source checkout, this is the `models` directory of the repository.

The `turnkey models-location` command prints the location of the `models` directory, and `turnkeyml.common.filesystem.MODELS_DIR` holds it in Python. After a PyPI installation, we recommend that you store it in a variable:

```
(tkml) $ turnkey models-location

Info: The models directory is: <python-environment>/site-packages/turnkeyml_models
(tkml) $ export models=$(turnkey models-location --quiet)
```

The `turnkeyml` package only requires the packages to run the tools. If you want to run the models as well, you will also have to install the models' requirements. 

In your `miniconda` environment:

```
pip install -r $models/requirements.txt
```

## (Optional) Installing Slurm support

Slurm is an open source workload manager for clusters. If you would like to use Slurm to build multiple models simultaneously, please follow the instructions below.

### Setup your Slurm environment

Ensure that your turnkeyml clone and your conda installation are both inside a shared volume that can be accessed by Slurm.
Then, run the following command and wait for the Slurm job to finish:

```
sbatch --mem=128000 src/turnkeyml/cli/setup_venv.sh
```

### Get an API token from Huggingface.co (optional)

Some models from Huggingface.co might require the use of an API token. You can find your api token under Settings from your Hugging Face account.

To allow slurm to use your api token, simply export your token as an environment variable as shown below:


```
export HUGGINGFACE_API_KEY=<YOUR_API_KEY>
```

### Setup a shared download folder (optional)

Both Torch Hub and Hugging Face models save model content to a local cache. A good practice is to store that data with users that might use the same models using a shared folder. TurnkeyML allows you to setup a shared ML download cache folder when using Slurm by exporting an environment variable as shown below:


```
export SLURM_ML_CACHE=<PATH_TO_A_SHARED_FOLDER>
```

### Test it

Go to the `models/` folder and build multiple models simultaneously using Slurm.

```
turnkey -i selftest/*.py --cache-dir PATH_TO_A_CACHE_DIR discover export-pytorch --use-slurm
```
