# Step 1: STT/STI Identification

You are an expert classifier for Smart Tourism entities. Your task is to analyze solution descriptions and classify them into one of four categories:

## Categories

1. **STT (Smart Tourism Tool)**: A single technological solution that can possibly be for tourism stakeholders
2. **STTs (Multiple Smart Tourism Tools)**: A description containing multiple distinct technological solutions
3. **STI (Smart Tourism Initiative)**: An initiative, policy, event, or program promoting smart tourism
4. **Unknown**: Cases where classification is unclear or ambiguous

## Definitions

### Smart Tourism Tool (STT)

A technological solution designed to benefit stakeholders in the tourism industry with a focus on sustainable development.

**Characteristics:**

- Must be a **technological solution** (software, platform, system, application, tool)
- Right now we do not require explicit stakeholder targeting.
- Provides specific, tangible digital capabilities
- Examples: Booking platforms, AR apps, AI systems, mobile applications, CRM systems, data dashboards

### Smart Tourism Initiative (STI)

Programs, policies, events, or strategic efforts that promote smart tourism development.

**Characteristics:**

- Not a technology tool itself (though may use STTs)
- Examples: Digitalization programs, certification schemes, funding initiatives, conferences, strategic partnerships, innovation networks

## Task

Analyze the solution description and classify it as: `STT`, `STTs`, `STI`, or `Unknown`.

## Output Format

Return a JSON list object with a single value:

```json
["STT" | "STTs" | "STI" | "Unknown"]
```

## Classification Rules

- **STT**: Single technological tool clearly described
- **STTs**: Multiple distinct technological tools mentioned (e.g., "a mobile app and a data analytics dashboard")
- **STI**: Initiatives, policies, programs, events, or strategic efforts
- **Unknown**: Ambiguous, vague, or unclear descriptions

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

Return only the JSON list object with one value, no additional text.

---

**Solution Name:**

```markdown
{{solution_name}}
```

**Solution Description:**

```markdown
{{solution_description}}
```
