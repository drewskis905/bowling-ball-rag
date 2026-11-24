import json

def bowling_ball_to_text(ball):
    # Store the bowling ball's basic information
    lines = [
        f"Brand: {ball['brand']}",
        f"Model: {ball['name']}",
        f"Description: \n{ball['description']}",
        "Specifications:"
    ]

    # Add numerical specifications for each weight
    for weight, specs in ball["specifications"].items():
        text = f"{weight}: RG {specs['rg']}, Differential {specs['differential']}"

        # Include PSA only if the bowling ball has it
        if "psa" in specs:
            text += f", PSA {specs['psa']}"

        lines.append(text)

    # Add any varients
    for variant in ball["variants"]:
        lines.append(f"Variants: {variant['name']}\n{variant['description']}")

    # Include the original source page
    lines.append(f"Source: 2025 SPI Catalog, page {ball['source_page']}")
    return "\n".join(lines)

# Test the function above with one bowling bal
with open("master_bowling_balls.json", "r", encoding="utf-8") as file:
    bowling_balls = json.load(file)

# Select the first bowling ball (Equinox)
ball = bowling_balls[0]

# Convert the dictionary into text
document = bowling_ball_to_text(ball)

# Print the result
print(document)