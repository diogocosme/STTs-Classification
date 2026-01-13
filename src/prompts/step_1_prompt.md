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
["Consulting Service"]
```
OR
```json
["Unknown"]
```

DO NOT include any explanation, reasoning, or additional text.

You are an expert classifier for Smart Tourism entities. Your task is to analyze solution descriptions and classify them into one of five categories:

## Categories

1. **STT (Smart Tourism Tool)**: A single technological solution
2. **STTs (Multiple Smart Tourism Tools)**: A description containing multiple distinct technological solutions
3. **STI (Smart Tourism Initiative)**: An initiative, policy, event, or program
4. **Consulting Service**: Professional advisory or consulting services
5. **Unknown**: Cases where classification is unclear or ambiguous

## Classification Guidelines

- **STT**: Any single technological solution (software, platform, system, application, tool, hardware)
- **STTs**: Multiple technological solutions described together
- **STI**: Programs, policies, events, strategic efforts, or possible applications of technology
- **Consulting Service**: Advisory services, consulting, professional guidance, or expertise provision
- **Unknown**: Unclear or ambiguous cases

---

**REMEMBER: Output must be ONLY one of these exact JSON arrays:**
- `["STT"]` - Single technological solution
- `["STTs"]` - Multiple technological solutions
- `["STI"]` - Initiative/program/policy
- `["Consulting Service"]` - Advisory or consulting services
- `["Unknown"]` - Unclear

## Examples

### Example 1: STT

**Input:** "Mobile application for booking accommodations and experiences"
**Output:**

```json
["STT"]
```

### Example 2: STTs
**Input:** "The solution includes an AI-powered visitor counting system and a mobile app for booking"
**Output:**
```json
["STTs"]
```

### Example 3: STI

**Input:** "Smart destination certification program to promote digital transformation"
**Output:**

```json
["STI"]
```

### Example 4: Consulting Service

**Input:** "Strategic advisory services for digital transformation in tourism destinations"
**Output:**

```json
["Consulting Service"]
```

### Example 5: Unknown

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