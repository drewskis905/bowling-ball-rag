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


# Only run this code when executing document_preparation.py directly
if __name__ == "__main__":

    # Test the function above with one bowling bal
    with open("master_bowling_balls.json", "r", encoding="utf-8") as file:
        bowling_balls = json.load(file)

    # convert every bowling ball dictionary into a text document
    documents = []
    for ball in bowling_balls:
        document = bowling_ball_to_text(ball)
        documents.append(document)

    # Print the result
    print(f"Successfully prepared {len(documents)} documents!")

    # Print the first document for verification
    print("\nFirst document:\n")
    print(documents[0])