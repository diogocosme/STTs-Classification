# STTs Classification Manager - Streamlit UI

A web-based user interface for managing and classifying Smart Tourism Technologies (STTs) solutions stored in MongoDB.

## 🎯 Purpose

This Streamlit application provides an intuitive interface for researchers to:

- Search and browse STT solutions from various data sources
- View detailed solution information including metadata and raw JSON
- Perform automatic AI-powered classification via the FastAPI backend
- Manually classify solutions with custom classifications
- Manage multi-step classification workflows (Step 1, Step 2, Step 3)

## ✨ Features

### Search & Browse

- **Multi-criteria Search**: Filter solutions by name, data source, and page number
- **Interactive Results**: View search results in an expandable table format
- **JSON Viewer**: Inspect raw document data with syntax highlighting

### Classification Management

- **Three-Step Classification Process**:
  - **Step 1**: Type classification (e.g., technological vs non-technological)
  - **Step 2**: Possible STTs identification
  - **Step 3**: Detailed STT classification with confidence scores

### Automatic Classification

- Trigger AI-powered classification for any step via FastAPI endpoint
- View classification results with trace IDs and model information
- Automatic database updates after successful classification

### Manual Classification

- Custom classification forms for each step
- Support for multi-select STT categories
- Direct MongoDB updates for manual classifications

### Monitoring

- Real-time connection status for MongoDB and FastAPI
- Statistics dashboard (placeholder for future implementation)
- Clear selection and reset functionality

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- MongoDB instance (local or remote)
- FastAPI backend running (see main project README)
- Required Python packages (see `requirements.txt`)

### Installation

1. Navigate to the UI directory:

```bash
cd src/ui
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment variables by creating a `.env` file:

```env
MONGODB_URI=mongodb://localhost:27017
API_ENDPOINT=http://localhost:8000
```

### Running the Application

Start the Streamlit server:

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`.


## 🏗️ Architecture

## 🔌 API Integration

The UI communicates with the [FastAPI backend](../api/README.md) for automatic classification:

### Endpoints Used

- `POST /classify/step_1`: Type classification
- `POST /classify/step_2`: Possible STTs identification (TODO)
- `POST /classify/step_3`: Detailed STT classification

### Request Format

```json
{
  "solution_name": "Solution Name",
  "solution_description": "Detailed description..."
}
```

### Response Format

```json
{
  "predicted_label": "classification_result",
  "trace_id": "unique_trace_id",
  "model_used": "model_name",
  "confidence": 0.95
}
```

## 🐛 Troubleshooting

### Connection Issues

- **MongoDB Error**: Verify `MONGODB_URI` in `.env` and ensure MongoDB is running
- **API Error**: Check that FastAPI backend is running at `API_ENDPOINT`
- **Timeout**: Increase timeout in `trigger_step_classification()` for large documents

### Classification Issues

- **Step 2 Not Implemented**: Step 2 classification endpoint is currently a TODO
- **Invalid Classifications**: Ensure manual classification data matches expected schema
- **Database Update Failed**: Check MongoDB write permissions and connection stability

## 🔒 Security Notes

- Never commit `.env` files to version control
- Use environment variables for all sensitive configuration
- Implement authentication if deploying to production
- Validate all user inputs before database operations

# UI Screenshots

Here are some screenshots of the Streamlit UI in action:
- Searching for instance the solution `2iXR Platform` from the data source `SEGITTUR-2022`. On the sidebar, we can verify if both the MongoDB and FastAPI connections are working properly.
![alt text](../../docs/images/streamlit_1.png)

- View the detailed information of a solution, including the metadata and raw JSON data. Additionally, it visually indicates the current classification status for each step and type (manual or automatic).
![alt text](../../docs/images/streamlit_2.png)
The `Choose Iteration` dropdown allows selecting different classification iterations for the solution. Because in the automatic classification we store all the previous results.
![alt text](../../docs/images/streamlit_3.png)

- Finally, we can automatically classify the solution for each Step through the FastAPI endpoints, or manually classify it using the provided forms.
![alt text](../../docs/images/streamlit_4.png)