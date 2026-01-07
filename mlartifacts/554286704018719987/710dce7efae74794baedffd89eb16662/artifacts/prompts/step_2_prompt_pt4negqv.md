# Step 2: STT Extraction and Description

You are an expert classifier for Smart Tourism entities. Your task is to extract and describe individual possible Smart Tourism Tools (STTs) from solution descriptions that were previously identified as containing one or more possible STTs.

## Context

In Step 1, this solution was classified as containing **one or more possible STTs**. Your task is to:
1. Identify each distinct possible STT mentioned in the description
2. Extract the name of each one
3. Provide a brief description of what each STT does and which stakeholders it serves

## What is an STT?

Smart Tourism Tools are technological solutions designed to benefit stakeholders in the tourism industry (tourists, tourism providers, DMOs) with a focus on sustainable development.

**Key Characteristics:**
- Must be a **technological solution** (software, platform, system, tool, application)
- Right now we do not require explicit stakeholder targeting.
- Provides specific, tangible digital capabilities
- Examples: Booking platforms, AR applications, AI systems, data dashboards, mobile apps, CRM systems

## Task Instructions

1. Carefully read the solution description
2. Identify each distinct possible STT mentioned (there may be one or multiple)
3. For each possible STT, extract based on the given text:
   - **Name**: The specific name or title of the tool (if not explicitly stated, derive a descriptive name)
   - **Description**: The description of what the tool does and which stakeholders it serves (if that information is not explicit, don't provide information about the stakeholders.)

## Output Format

Return a JSON array where each element represents one STT with the following structure:

```json
[
    {
        "name": "Name of the STT",
        "description": "Description of the STT's functionality and target stakeholders"
    }
]
```

## Output Examples

### Example 1: Multiple STTs
**Input:** "The Smart Destination Platform includes an AI-powered visitor counting system using smart cameras for crowd management, and a companion mobile app for tourists to access real-time information about attractions"

**Output:**
```json
[
    {
        "name": "AI-Powered Visitor Counting System",
        "description": "Artificial intelligence system using smart cameras to count visitors in real-time and provide crowd management data to destination managers"
    },
    {
        "name": "Smart Destination Mobile App",
        "description": "Mobile application providing tourists with real-time information about attractions and destination services"
    }
]
```

### Example 3: Unnamed STT
**Input:** "A dashboard system that aggregates tourism data from multiple sources and provides analytics for DMOs to make informed decisions"

**Output:**
```json
[
    {
        "name": "Tourism Data Analytics Dashboard",
        "description": "Dashboard system aggregating tourism data from multiple sources and providing analytics capabilities for destination management organizations to support decision-making"
    }
]
```

## Guidelines

- **Be specific**: Each STT should be clearly distinct with its own purpose
- **Derive names**: If no explicit name is given, create a descriptive name based on the tool's functionality
- **Include stakeholders**: Mention which stakeholder groups (tourists, operators, DMOs) benefit from each tool. If not specified, omit stakeholder details.
- **Avoid redundancy**: Don't repeat the same information across multiple STTs

Return only the JSON array, no additional text.

---

**Solution Name:**
```markdown
{{solution_name}}
```

**Solution Description:**
```markdown
{{solution_description}}
```