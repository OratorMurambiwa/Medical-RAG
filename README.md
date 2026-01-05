# Medical RAG Demo

A Retrieval-Augmented Generation (RAG) chatbot demo for medical information retrieval. This application uses a pre-trained FAISS index and sentence embeddings to provide relevant medical condition information based on user-described symptoms.

## Features

- **Symptom-based Search**: Input symptoms or medical questions to retrieve related conditions
- **Retrieval-Augmented Responses**: Combines vector similarity search with structured medical data
- **Interactive Chat Interface**: Built with Streamlit for easy web-based interaction
- **Medical Dataset Integration**: Uses a curated dataset of diseases, symptoms, and treatments
- **Safety Disclaimers**: Includes appropriate medical disclaimers for non-professional use

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository:
   ```bash
   git clone <repository-url>
   cd "Medical RAG"
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Ensure the `rag_artifacts/` directory contains the necessary files:
   - `config.pkl`: Configuration file with model settings
   - `disease_index.faiss`: FAISS vector index for similarity search
   - `disease_rows.parquet`: Dataset containing disease information

## Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

Open your web browser and navigate to the provided local URL (typically `http://localhost:8501`).

### How to Use

1. Type your symptoms or medical question in the chat input
2. The system will retrieve and display relevant medical conditions
3. Each result includes:
   - Condition name
   - Common symptoms
   - Common treatments (if available)
   - Contagious/Chronic status

**Important**: This is a demonstration tool only. Always consult healthcare professionals for medical advice.

## Training

To understand how the RAG model was trained and to follow along with the training process, check out this Google Colab notebook:

[Medical RAG Training Notebook](https://colab.research.google.com/drive/18q3WOJ-PkK255NRTEmk2tDXLm12R67ju?usp=sharing)

The notebook covers:
- Data preprocessing
- Embedding generation
- FAISS index creation
- Model training and evaluation

## Project Structure

```
Medical RAG/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── rag_artifacts/
    ├── config.pkl           # Model configuration
    ├── disease_index.faiss  # FAISS vector index
    └── disease_rows.parquet # Medical dataset
```

## Dependencies

- `streamlit`: Web application framework
- `pandas`: Data manipulation
- `pyarrow`: Parquet file handling
- `faiss-cpu`: Vector similarity search
- `sentence-transformers`: Text embedding models
- `numpy`: Numerical computing

## Dataset

The application uses a medical dataset containing information about various diseases, including:
- Disease names
- Associated symptoms
- Treatment options
- Contagious/Chronic status

**Dataset Source**: [Disease Symptoms and Treatments Dataset on Kaggle](https://www.kaggle.com/datasets/snmahsa/disease-symptoms-and-treatments-dataset?utm_source=chatgpt.com)

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

This application is for educational and demonstration purposes only. It is not intended to provide medical advice, diagnosis, or treatment. The information provided may not be accurate or up-to-date. Always consult qualified healthcare professionals for medical concerns.