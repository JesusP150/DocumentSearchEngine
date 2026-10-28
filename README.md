#  Document Search Engine

Course project showing how natural language processing can help users find relevant information within a collection of documents.


## Overview

The application will allow users to upload documents and search them using natural language questions. It will return ranked passages with the original document name and page number.

The project will compare semantic search against a keyword-based search baseline to evaluate when each approach retrieves useful information.

## Problem Statement

People often describe a topic using different words than those used in a document. A search system that relies on matching words can miss relevant information.

For example:

- **Question:** “Can I turn in my homework late?”
- **Relevant passage:** “Assignments submitted after the deadline receive a 10% deduction per day.”

The goal is to retrieve this passage despite differences in wording.


## Implementation Plan

1. Implement PDF extraction and passage generation.
2. Build the keyword-search baseline.
3. Integrate the  model and similarity search.
4. Create a minimal upload and search interface.
5. Build the evaluation set and run comparisons.
6. Document results, limitations, and conclusions.

