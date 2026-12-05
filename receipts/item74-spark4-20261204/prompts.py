"""Six-prompt Qwen4 panel from the prior FITQ qualification."""

PROMPTS = {
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two doctests.",
    "prose": "Explain to a curious teenager how a refrigerator moves heat from inside to outside. Use one paragraph.",
    "structured": "Return only JSON: an array of three objects with keys city, country and population for European capitals.",
    "math": "A train leaves at 9:40 and arrives at 13:05. How long is the trip in minutes? Show the steps briefly.",
    "multilingual": "Translate into German and French: 'The meeting is moved to Thursday afternoon because of the holiday.'",
    "tools": "List the shell commands to create a Python virtual environment, activate it and install requests, one per line.",
}
