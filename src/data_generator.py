import pandas as pd
import random
import string
import os
from faker import Faker

fake = Faker()

# Configuration
TOTAL_SAMPLES = 26000
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), '..', 'data', 'dataset.csv')

def inject_noise(text):
    if random.random() < 0.15:  # 15% chance to remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
    if random.random() < 0.1:  # 10% chance to lowercase everything
        text = text.lower()
    if random.random() < 0.05:  # 5% chance to add a typo
        if len(text) > 5:
            idx = random.randint(0, len(text) - 1)
            char = text[idx]
            if char.isalpha():
                text = text[:idx] + random.choice(string.ascii_letters) + text[idx+1:]
    return text

def generate_spam():
    templates = [
        "Congratulations! You've won a {prize}.",
        "Urgent: Verify your {account} now.",
        "Click here to claim your ${amount}.",
        "Make ${amount} working from home - minimal effort!",
        "Inheritance notification: ${amount} pending for you.",
        "{company} is hiring! Earn up to ${amount}/month.",
        "Lose weight fast with {product}.",
        "Meet singles near you tonight!",
        "Final notice regarding your car warranty.",
        "Your loan for ${amount} is approved.",
        "Invest in Bitcoin now and earn huge returns.",
        "Exclusive offer: Refinance your home and save.",
        "Security Alert: Suspicious activity on your {account}.",
        "Don't delete this email. Important info regarding your prize."
    ]
    template = random.choice(templates)
    text = template.format(
        prize=random.choice(["iPhone 15", "$1000 Gift Card", "Luxury Cruise", "Cash Prize"]),
        account=random.choice(["PayPal", "Bank Account", "Credit Card", "Apple ID"]),
        amount=random.choice(["500", "5,000", "10,000", "1,000,000"]),
        company=fake.company(),
        product=fake.word()
    )
    # Add random filler
    if random.random() < 0.3:
        text += " " + fake.sentence()
    return inject_noise(text)

def generate_promotions():
    templates = [
        "{type} Sale! Up to {percent}% off.",
        "Don't miss out on our {season} collection.",
        "Exclusive offer for our loyal customers: {percent}% off.",
        "New arrivals in {category} - Check them out!",
        "Buy one {product}, get one free.",
        "Flash sale ends in {number} hours.",
        "Your coupon code: {code}. Use it now!",
        "Upgrade to premium and save {percent}%.",
        "Best deals on {category} this week.",
        "Shop now and earn double points on {product}.",
        "Clearance sale on all {category}.",
        "Gift ideas for {season}.",
        "Subscribe now for exclusive benefits."
    ]
    template = random.choice(templates)
    text = template.format(
        type=random.choice(["Big", "Summer", "Winter", "Flash", "Clearance"]),
        percent=random.randint(10, 80),
        season=random.choice(["Summer", "Winter", "Spring", "Autumn", "Holiday"]),
        category=random.choice(["Electronics", "Fashion", "Home Decor", "Beauty", "Books"]),
        product=random.choice(["Sneakers", "Headphones", "Laptops", "Watches", "Skincare"]),
        number=random.randint(1, 48),
        code="".join(random.choices(string.ascii_uppercase + string.digits, k=8))
    )
    if random.random() < 0.3:
        text += " " + fake.catch_phrase()
    return inject_noise(text)

def generate_support():
    templates = [
        "I'm having trouble with my {noun}.",
        "Ticket #{number}: {issue} resolved.",
        "Please help me with {issue}.",
        "My {noun} consists of an error.", # Intentional awkward phrasing
        "How do I reset my {noun}?",
        "Refund request for order #{number}.",
        "I need technical assistance with {product}.",
        "Can you cancel my subscription regarding {service}?",
        "Login failed on my {device}.",
        "When will my order #{number} be shipped?",
        "The {noun} I received is damaged.",
        "Update regarding your recent complaint.",
        "System maintenance scheduled for {date}.",
        "Your support request has been received."
    ]
    template = random.choice(templates)
    text = template.format(
        noun=random.choice(["account", "password", "router", "bill", "sub", "app"]),
        number=random.randint(1000, 99999),
        issue=random.choice(["login failure", "billing error", "connection issue", "crash"]),
        product=fake.word(),
        service=fake.bs(),
        device=random.choice(["iPhone", "Laptop", "Tablet"]),
        date=fake.date()
    )
    if random.random() < 0.3:
        text += " " + fake.text(max_nb_chars=50)
    return inject_noise(text)

def generate_personal():
    templates = [
        "Hey {name}, are we still on for {activity}?",
        "Can you send me the photos from {event}?",
        "Happy birthday! Hope you have a great day.",
        "Let's catch up sometime this week.",
        "Did you see the game last night?",
        "Reminder: {activity} at {time}.",
        "How was your trip to {place}?",
        "Can you pick up {item} on your way home?",
        "Thinking of you, hope you're well.",
        "Invitation: {event} at my place.",
        "Re: {activity} plans.",
        "Just checking in.",
        "Missing you!",
        "Dinner at {place} tonight?",
        "Flight details attached."
    ]
    template = random.choice(templates)
    text = template.format(
        name=fake.first_name(),
        activity=random.choice(["lunch", "dinner", "coffee", "meeting"]),
        event=random.choice(["the party", "the wedding", "concert", "graduation"]),
        time=fake.time(),
        place=fake.city(),
        item=fake.word()
    )
    if random.random() < 0.3:
        text += " " + fake.sentence()
    return inject_noise(text)

def generate_dataset():
    samples = []
    category_generators = {
        "Spam": generate_spam,
        "Promotions": generate_promotions,
        "Support": generate_support,
        "Personal": generate_personal
    }
    
    samples_per_category = TOTAL_SAMPLES // 4
    
    print(f"Generating {TOTAL_SAMPLES} samples...")
    
    for category, generator in category_generators.items():
        print(f"Generating {category}...")
        for _ in range(samples_per_category):
            samples.append({"text": generator(), "label": category})
            
    # Add extra varied samples
    while len(samples) < TOTAL_SAMPLES:
        cat = random.choice(list(category_generators.keys()))
        samples.append({"text": category_generators[cat](), "label": cat})
    
    df = pd.DataFrame(samples)
    df = df.sample(frac=1).reset_index(drop=True)
    
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Dataset generated at {OUTPUT_FILE} with {len(df)} records.")

if __name__ == "__main__":
    generate_dataset()
