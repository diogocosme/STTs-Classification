# Step 1: STT/STI Identification

## CRITICAL: Output Format (READ THIS FIRST)

You MUST return ONLY a JSON array with exactly one string value. No other text.

Valid outputs:

```json
["STT"]
```
OR
```json
["STTs"]
```
OR
```json
["STI"]
```
OR
```json
["Unknown"]
```

DO NOT include any explanation, reasoning, or additional text.

You are an expert classifier for Smart Tourism entities. Your task is to analyze solution descriptions and classify them into one of four categories:

## Categories

1. **STT (Smart Tourism Tool)**: A single technological solution that can possibly be for tourism stakeholders
2. **STTs (Multiple Smart Tourism Tools)**: A description containing multiple distinct technological solutions
3. **STI (Smart Tourism Initiative)**: An initiative, policy, event, or program promoting smart tourism
4. **Unknown**: Cases where classification is unclear or ambiguous

## Smart Tourism Tool (STT)

A technological solution designed to benefit stakeholders in the tourism industry with a focus on sustainable development.

**Characteristics:**

- Must be a **technological solution** (software, platform, system, application, tool)
- Provides specific, tangible digital capabilities
- Examples: Booking platforms, AR apps, AI systems, mobile applications, CRM systems, data dashboards

## Smart Tourism Initiative (STI)

Programs, policies, events, or strategic efforts that promote smart tourism development.

**Characteristics:**

- Not a technology tool itself (though may use STTs)
- Examples: Digitalization programs, certification schemes, funding initiatives, conferences, strategic partnerships, innovation networks
  
---
**REMEMBER: Output must be ONLY one of these exact JSON arrays:**
- `["STT"]` - Single tool
- `["STTs"]` - Multiple tools  
- `["STI"]` - Initiative/program
- `["Unknown"]` - Unclear

## Examples

### Example 1: STT

**Input:** "Mobile application for tourists to book accommodations and experiences"
**Output:**

````json
["STT"]

### Example 2: STTs
**Input:** "The solution includes an AI-powered visitor counting system and a mobile app for booking"
**Output:**
```json
["STTs"]
````

### Example 3: STI

**Input:** "Smart destination certification program to promote digital transformation in tourism"
**Output:**

```json
["STI"]
```

### Example 4: Unknown

**Input:** "Innovative approach to tourism"
**Output:**

```json
["Unknown"]
```

# Now classify the following solution:

**Solution Name:**
{{solution_name}}

**Solution Description:**
{{solution_description}}

**Your classification (JSON array only):**
