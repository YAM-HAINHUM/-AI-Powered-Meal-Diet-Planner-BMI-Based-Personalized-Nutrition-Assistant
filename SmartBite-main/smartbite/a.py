# app.py
import os
import io
import csv
import datetime as dt
import random
import uuid   # ✅ FIXED missing import
from functools import wraps

from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, session, jsonify, send_file
)
from flask_cors import CORS
from pymongo import MongoClient
from werkzeug.security import generate_password_hash, check_password_hash

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

import jwt

# ------------------- Config -------------------
APP_PORT = int(os.getenv("SMARTBITE_PORT", 5000))
DEBUG = os.getenv("SMARTBITE_DEBUG", "True").lower() in ("1", "true", "yes")

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB", "auto_diet_db")

JWT_SECRET = os.getenv("SMARTBITE_JWT_SECRET", "dev-secret")
JWT_ALG = "HS256"

DATASET_DIR = os.getenv("DATASET_DIR", "dataset")

# ------------------- App Init -------------------
app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.getenv("SMARTBITE_SECRET_KEY", "supersecret")
CORS(app)

client = MongoClient(MONGO_URI)
db = client[DB_NAME]

# collections
users_collection = db["users"]
diet_collection = db["diet_plans"]
grocery_collection = db["grocery_lists"]
health_data = db["health_data"]
grocery_data = db["grocery_data"]
meal_planner = db["meal_planner"]
activity_log = db["activity_log"]

# ------------------- JWT helpers -------------------
def make_jwt(payload, exp_minutes=60*24*7):
    payload = dict(payload)
    payload["exp"] = dt.datetime.utcnow() + dt.timedelta(minutes=exp_minutes)
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)

def decode_jwt(token):
    return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])

def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "username" in session:
            return f(*args, **kwargs)
        auth = request.headers.get("Authorization")
        if auth and auth.startswith("Bearer "):
            token = auth.split(" ", 1)[1]
            try:
                payload = decode_jwt(token)
                request.jwt = payload
                return f(*args, **kwargs)
            except Exception:
                return jsonify({"error": "Invalid token"}), 401
        return redirect(url_for("login"))
    return wrapper

# ------------------- Dataset loading -------------------
datasets = {}
nutrition_df = pd.DataFrame()
food_df = pd.DataFrame()
grocery_df = pd.DataFrame()
recipes_df = pd.DataFrame()
reviews_df = pd.DataFrame() 

# Load datasets with correct paths
recipes = pd.read_csv("dataset/recipes.csv")   # must include columns: id, name, details, calories
reviews = pd.read_csv("dataset/reviews.csv")  
if os.path.exists(DATASET_DIR):
    for fname in os.listdir(DATASET_DIR):
        if fname.endswith(".csv"):
            path = os.path.join(DATASET_DIR, fname)
            try:
                df = pd.read_csv(path, on_bad_lines="skip")
                datasets[fname] = df
                print(f"✅ Loaded dataset: {fname} ({len(df)} rows)")
            except Exception as e:
                print(f"⚠️ Failed loading {fname}: {e}")

nutrition_df = datasets.get("CSV_VERSION.csv", datasets.get("nutrition.csv", pd.DataFrame()))
food_df = datasets.get("indian_food.csv", datasets.get("food.csv", pd.DataFrame()))
grocery_df = datasets.get("Grocery_data (1).csv", datasets.get("grocery.csv", pd.DataFrame()))
recipes_df = datasets.get("recipes.csv", datasets.get("recipe.csv", pd.DataFrame()))
reviews_df = datasets.get("reviews.csv", pd.DataFrame())

# ------------------- Model training -------------------
model = None
label_encoder = None

try:
    if not nutrition_df.empty:
        target_col = None
        for cand in ["Category", "category", "FoodGroup", "Group", "Type"]:
            if cand in nutrition_df.columns:
                target_col = cand
                break
        numeric_cols = [c for c in nutrition_df.columns if pd.api.types.is_numeric_dtype(nutrition_df[c])]
        if target_col and numeric_cols:
            df_model = nutrition_df.dropna(subset=[target_col] + numeric_cols)
            label_encoder = LabelEncoder()
            y = label_encoder.fit_transform(df_model[target_col].astype(str))
            X = df_model[numeric_cols]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            print("✅ Trained RandomForest model on nutrition dataset")
        else:
            print("⚠️ Nutrition dataset loaded but no suitable target column found.")
    else:
        print("⚠️ No nutrition dataset found for model training.")
except Exception as e:
    print("⚠️ Model training failed:", e)
    model = None
    label_encoder = None

# ------------------- In-memory DB -------------------
USERS = {}

def objid_to_str(doc):
    if not doc:
        return doc
    if isinstance(doc, list):
        return [objid_to_str(d) for d in doc]
    doc = dict(doc)
    if "_id" in doc:
        doc["_id"] = str(doc["_id"])
    return doc

def safe_sample(df, n=5):
    if df is None or df.empty:
        return []
    n = min(n, len(df))
    return df.sample(n).to_dict(orient="records")

# ------------------- Auth -------------------
@app.route("/auth/anonymous", methods=["POST"])
def anonymous_login():
    user_id = str(uuid.uuid4())
    USERS[user_id] = {}
    return jsonify({"userId": user_id})

@app.route("/user/<user_id>/data", methods=["GET"])
def get_user(user_id):
    if user_id not in USERS:
        return jsonify({"error": "User not found"}), 404
    return jsonify(USERS[user_id])

@app.route("/user/<user_id>/data", methods=["POST"])
def create_user(user_id):
    data = request.get_json()
    USERS[user_id] = data
    return jsonify({"message": "User created", "data": data})

@app.route("/user/<user_id>/data", methods=["PUT"])
def update_user(user_id):
    if user_id not in USERS:
        return jsonify({"error": "User not found"}), 404
    data = request.get_json()
    USERS[user_id] = data
    return jsonify({"message": "User updated", "data": data})


# ------------------- Routes (UI) -------------------
@app.route('/')
def index():
    return render_template('index.html')


# ------------------- SIGNUP -------------------
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if not email or not password or not confirm_password:
            flash("All fields are required.", "error")
            return redirect(url_for('signup'))

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "error")
            return redirect(url_for('signup'))

        if password != confirm_password:
            flash("Passwords do not match.", "error")
            return redirect(url_for('signup'))

        user_exists = users_collection.find_one({"email": email})
        if user_exists:
            flash("Email already registered.", "error")
            return redirect(url_for('signup'))

        hashed_password = generate_password_hash(password)
        new_user = {"email": email, "password": hashed_password}
        users_collection.insert_one(new_user)

        flash("Account created successfully! Please log in.", "success")
        return redirect(url_for('login'))

    return render_template('Sign up.html')


# ------------------- LOGIN -------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        user = users_collection.find_one({"email": email})
        if not user:
            flash("Invalid credentials!", "error")
            return redirect(url_for("login"))

        if not check_password_hash(user["password"], password):
            flash("Invalid credentials!", "error")
            return redirect(url_for("login"))

        session["username"] = email
        session["user_id"] = str(user["_id"])
        token = make_jwt({"sub": str(user["_id"]), "email": email})

        flash("Login successful!", "success")
        return redirect(url_for("dashboard"))

    return render_template("Sign in.html")


# ------------------- FORGOT PASSWORD -------------------
@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form.get("email")
        user = users_collection.find_one({"email": email})

        if user:
            flash("Password reset link has been sent to your email.", "success")
        else:
            flash("No account found with that email.", "error")
        return redirect(url_for("login"))

    return render_template("forgotpass.html")

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", user=session.get("username"))

@app.route("/diet_profile")
@login_required
def diet_profile():
    return render_template("diet_profile.html", user=session.get("username"))

@app.route("/logout")
def logout():
    session.pop("username", None)
    session.pop("token", None)
    return render_template("logout.html")

# ------------------- Main feature routes -------------------
@app.route("/dietplan")
@login_required
def dietplan():
    if nutrition_df.empty:
        return "Nutrition dataset not found!", 404
    # choose columns that commonly exist
    cols = [c for c in ["Shrt_Desc", "Energ_Kcal", "Protein_(g)", "Carbohydrt_(g)", "Lipid_Tot_(g)"] if c in nutrition_df.columns]
    plan = nutrition_df[cols].sample(min(7, len(nutrition_df))).to_dict(orient="records")
    return render_template("dietplan.html", plan=plan, user=session.get("username"))

@app.route("/grocery")
@login_required
def grocery():
    if grocery_df.empty:
        return "Grocery dataset not found!", 404
    # pick cheapest items if price available else sample
    col_price = None
    for cand in ["price", "Price", "cost", "Cost"]:
        if cand in grocery_df.columns:
            col_price = cand
            break
    if col_price:
        optimized = grocery_df.sort_values(col_price).head(10).to_dict(orient="records")
    else:
        optimized = grocery_df.sample(min(10, len(grocery_df))).to_dict(orient="records")
    return render_template("grocery.html", items=optimized, user=session.get("username"))

@app.route("/generate_diet", methods=["POST"])
@login_required
def generate_diet():
    try:
        height = float(request.form.get("height", 170))
        weight = float(request.form.get("weight", 65))
        goal = request.form.get("goal", "maintain")
    except Exception:
        return jsonify({"error": "invalid input"}), 400

    calorie_needs = weight * 24
    if goal == "gain":
        calorie_needs += 500
    elif goal == "lose":
        calorie_needs -= 500

    meals = safe_sample(nutrition_df, n=5)
    grocery_list = safe_sample(grocery_df, n=10)

    diet_collection.insert_one({
        "user": session["username"],
        "calorie_needs": calorie_needs,
        "meals": meals,
        "grocery_list": grocery_list,
        "created_at": dt.datetime.utcnow()
    })

    return jsonify({"calories": calorie_needs, "meals": meals, "grocery_list": grocery_list})

# ------------------- API endpoints for dashboard (AJAX) -------------------
@app.route("/api/dashboard/<user_id>", methods=["GET"])
def get_dashboard(user_id):
    health = health_data.find_one({"userId": user_id}) or {}
    grocery = grocery_data.find_one({"userId": user_id}) or {}
    meals = meal_planner.find_one({"userId": user_id}) or {}
    return jsonify({
        "healthData": objid_to_str(health),
        "groceryData": objid_to_str(grocery),
        "mealPlanner": objid_to_str(meals)
    })

@app.route("/api/water/<user_id>", methods=["POST"])
def update_water(user_id):
    data = request.json or {}
    new_count = int(data.get("waterIntake", 0))
    health_data.update_one({"userId": user_id}, {"$set": {"waterIntake": new_count, "updatedAt": dt.datetime.utcnow()}}, upsert=True)
    return jsonify({"message": "Water intake updated", "waterIntake": new_count})

@app.route("/api/grocery/<user_id>", methods=["POST"])
def update_grocery(user_id):
    data = request.json or {}
    grocery_data.update_one({"userId": user_id}, {"$set": data, "updatedAt": dt.datetime.utcnow()}, upsert=True)
    return jsonify({"message": "Grocery list updated"})


@app.route("/api/grocery/<user_id>/move", methods=["POST"])
def move_grocery_item(user_id):
    data = request.json or {}
    item = data.get("item")
    grocery = grocery_data.find_one({"userId": user_id}) or {}
    shopping = grocery.get("shoppingList", [])
    pantry = grocery.get("pantry", [])
    if item in shopping:
        shopping.remove(item)
        pantry.append(item)
    else:
        return jsonify({"error": "Item not in shopping list"}), 404
    grocery_data.update_one({"userId": user_id}, {"$set": {"shoppingList": shopping, "pantry": pantry, "updatedAt": dt.datetime.utcnow()}}, upsert=True)
    return jsonify({"message": "Item moved", "pantry": pantry, "shoppingList": shopping})

@app.route("/api/activity/<user_id>", methods=["POST"])
def log_activity(user_id):
    data = request.json or {}
    activity_log.insert_one({"userId": user_id, "message": data.get("message"), "timestamp": dt.datetime.utcnow()})
    return jsonify({"message": "Activity logged"})

@app.route("/api/activity/<user_id>", methods=["GET"])
def get_activity(user_id):
    logs = list(activity_log.find({"userId": user_id}).sort("timestamp", -1).limit(100))
    for log in logs:
        log["_id"] = str(log["_id"])
        log["timestamp"] = log["timestamp"].isoformat() if isinstance(log.get("timestamp"), dt.datetime) else log.get("timestamp")
    return jsonify(logs)

@app.route("/api/mealplanner/<user_id>", methods=["POST"])
def generate_mealplan(user_id):
    # Basic generated plan (you can replace with model/LLM)
    plan_dict = {
        "Monday": "Chicken Sate with Peanut Sauce",
        "Tuesday": "Grilled chicken with salad",
        "Wednesday": "Biryani",
        "Thursday": "Chickpea curry with rice",
        "Friday": "Fish tacos",
        "Saturday": "Homemade pizza",
        "Sunday": "Roast veggies and quinoa"
    }
    # Convert dict to list of objects with day and meal keys for frontend
    plan = [{"day": day, "meal": meal} for day, meal in plan_dict.items()]
    meal_planner.update_one({"userId": user_id}, {"$set": {"plan": plan, "generatedAt": dt.datetime.utcnow()}}, upsert=True)
    return jsonify({"message": "Meal plan generated", "mealPlanner": plan})

def load_recipes_from_csv():
    recipes = []
    with open("dataset/recipes.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        print("👉 CSV columns found:", reader.fieldnames)  # <-- check headers
        for row in reader:
            print(row)  # 👈 see what keys are available in each row
            break  # stop after first row for testing
    return recipes

recipes_data = load_recipes_from_csv()


# ------------------- NEW: Recipes & Recommendations -------------------
@app.route("/api/recipes", methods=["GET"])
def list_recipes():
    # If recipes_df exists, return top N names
    if not recipes_df.empty:
        subset = recipes_df.head(200)
        # Attempt to gather name, ingredients, cuisine
        results = []
        for _, r in subset.iterrows():
            rec = {}
            if "name" in recipes_df.columns:
                rec["name"] = r.get("name")
            else:
                # try first column as name
                rec["name"] = r.iloc[0]
            # try to include ingredients and other metadata if present
            for col in ["ingredients", "ingredient", "ingredients_list", "ingr"]:
                if col in recipes_df.columns:
                    rec["ingredients"] = r.get(col)
                    break
            if "cuisine" in recipes_df.columns:
                rec["cuisine"] = r.get("cuisine")
            results.append(rec)
        return jsonify(results)
    # fallback: small static pool
    static = [
        {"name":"Grilled Chicken with Roasted Vegetables","ingredients":["chicken","olive oil","carrot","broccoli"],"calories":550},
        {"name":"Lentil Soup","ingredients":["lentils","tomato","onion","garlic"],"calories":350}
    ]
    return jsonify(static)

@app.route("/api/recipes/<name>", methods=["GET"])
def recipe_lookup(name):
    name = name.lower()
    if not recipes_df.empty:
        # try to find by name contains
        candidates = recipes_df[recipes_df.apply(lambda row: any(name in str(v).lower() for v in row.values), axis=1)]
        if not candidates.empty:
            # pick first match
            row = candidates.iloc[0]
            rec = row.to_dict()
            # convert any NaNs to None
            rec = {k: (None if (pd.isna(v) or v==v.__class__()) else v) for k,v in rec.items()}
            return jsonify(rec)
    # fallback
    return jsonify({"name": name, "ingredients": [], "notes": "Recipe not found in dataset; fallback response."}), 404

@app.route("/api/recommend/<user_id>", methods=["GET"])
def recommend_foods(user_id):
    # behavior: if model available, use it to predict category then return sample items of that category
    # else: return highest-protein or calorie-based suggestions from nutrition_df
    if model is not None and label_encoder is not None and not nutrition_df.empty:
        # create a sample feature vector from mean of numeric columns
        numeric_cols = [c for c in nutrition_df.columns if pd.api.types.is_numeric_dtype(nutrition_df[c])]
        if numeric_cols:
            mean_vec = nutrition_df[numeric_cols].mean().to_frame().T
            try:
                pred = model.predict(mean_vec)[0]
                cat = label_encoder.inverse_transform([pred])[0]
            except Exception:
                cat = None
        else:
            cat = None
        # filter nutrition_df by category if available
        if cat and "Category" in nutrition_df.columns:
            cand = nutrition_df[nutrition_df["Category"].astype(str).str.lower() == str(cat).lower()]
            sample = cand.sample(min(7, len(cand))).to_dict(orient="records") if not cand.empty else safe_sample(nutrition_df, 7)
        else:
            # fallback: return top protein items
            if "Protein_(g)" in nutrition_df.columns:
                sample = nutrition_df.sort_values("Protein_(g)", ascending=False).head(7).to_dict(orient="records")
            else:
                sample = safe_sample(nutrition_df, 7)
        return jsonify({"recommendations": sample})
    else:
        # model not present: return high protein / balanced suggestions
        if not nutrition_df.empty:
            if "Protein_(g)" in nutrition_df.columns:
                recs = nutrition_df.sort_values("Protein_(g)", ascending=False).head(7).to_dict(orient="records")
            elif "Energ_Kcal" in nutrition_df.columns:
                recs = nutrition_df.sort_values("Energ_Kcal", ascending=False).head(7).to_dict(orient="records")
            else:
                recs = safe_sample(nutrition_df, 7)
            return jsonify({"recommendations": recs})
        return jsonify({"recommendations": []})

# ------------------- NEW: Chatbot endpoint (dataset-based fallback) -------------------
@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    user_id = data.get("userId")
    message = (data.get("message") or "").lower()

    # Very simple rule-based replies using dataset
    if "dinner" in message or "lunch" in message:
        # return today's meal from meal_planner if present
        mp = meal_planner.find_one({"userId": user_id}) or {}
        plan = mp.get("plan") or {}
        # try to pick current weekday
        day_names = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        today = day_names[dt.datetime.utcnow().weekday()]
        reply = plan.get(today) or f"I recommend: {random.choice(safe_sample(recipes_df, 1)).get('name', 'a healthy meal') if not recipes_df.empty else 'a balanced meal'}"
        return jsonify({"reply": reply})

    if "protein" in message:
        # return top protein foods
        if not nutrition_df.empty and "Protein_(g)" in nutrition_df.columns:
            top = nutrition_df.sort_values("Protein_(g)", ascending=False).head(5)
            items = top[["Shrt_Desc","Protein_(g)"]] if "Shrt_Desc" in top.columns else top.head(5)
            return jsonify({"reply": "Top protein foods", "items": items.to_dict(orient="records")})
        return jsonify({"reply": "No nutrition data available."})

    if "calorie" in message:
        if not nutrition_df.empty and "Energ_Kcal" in nutrition_df.columns:
            low = nutrition_df.sort_values("Energ_Kcal").head(5)
            return jsonify({"reply": "Low calorie picks", "items": low.to_dict(orient="records")})
        return jsonify({"reply": "No nutrition data available."})

    # fallback small talk
    generic = [
        "Try asking: 'What's my dinner?', 'Recommend high-protein breakfast', or 'Generate meal plan'.",
        "I can suggest recipes, groceries, or generate a weekly meal plan for you.",
        "Ask me for a grocery list, or say 'export grocery' to download your list."
    ]
    return jsonify({"reply": random.choice(generic)})

# ------------------- NEW: analytics & progress -------------------
@app.route("/api/progress/<user_id>", methods=["GET"])
def progress(user_id):
    # returns weekly calories array and water intake
    # read from health_data collection if stored daily values; else return analytics sample
    record = health_data.find_one({"userId": user_id}) or {}
    weekly = record.get("weeklyCalories")
    if not weekly:
        # use analytics from dataset or random sample
        if not nutrition_df.empty and "Energ_Kcal" in nutrition_df.columns:
            sample_vals = list(nutrition_df["Energ_Kcal"].sample(min(7, len(nutrition_df))).values)
            weekly = [int(v) for v in sample_vals]
        else:
            weekly = [2000,2100,1900,2200,1800,2050,1950]
    water = record.get("waterHistory", [0]*7)
    return jsonify({"weeklyCalories": weekly, "waterHistory": water})

# ------------------- NEW: Export grocery list as CSV -------------------
@app.route("/api/export_grocery/<user_id>", methods=["GET"])
def export_grocery(user_id):
    g = grocery_data.find_one({"userId": user_id}) or {}
    shopping = g.get("shoppingList", [])
    # shopping could be list of dicts or strings
    rows = []
    for item in shopping:
        if isinstance(item, dict):
            rows.append({"name": item.get("name", ""), "category": item.get("category", "")})
        else:
            rows.append({"name": item, "category": ""})
    # create CSV in-memory
    si = io.StringIO()
    writer = csv.DictWriter(si, fieldnames=["name","category"])
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    mem = io.BytesIO()
    mem.write(si.getvalue().encode("utf-8"))
    mem.seek(0)
    filename = f"grocery_{user_id}_{dt.datetime.utcnow().strftime('%Y%m%d')}.csv"
    return send_file(mem, mimetype="text/csv", as_attachment=True, download_name=filename)

# ------------------- Health check -------------------
@app.route("/health")
def health():
    return jsonify({"ok": True, "time": dt.datetime.utcnow().isoformat() + "Z"})

# ------------------- Run -------------------
@app.route("/recipe_detail/<name>")
@login_required
def recipe_detail(name):
    name_lower = name.lower()
    if not recipes_df.empty:
        candidates = recipes_df[recipes_df.apply(lambda row: any(name_lower in str(v).lower() for v in row.values), axis=1)]
        if not candidates.empty:
            recipe = candidates.iloc[0].to_dict()
            # convert NaNs to None
            recipe = {k: (None if (pd.isna(v) or v==v.__class__()) else v) for k,v in recipe.items()}
            return render_template("recipe_detail.html", recipe=recipe, user=session.get("username"))
    return render_template("recipe_detail.html", recipe=None, user=session.get("username"), error="Recipe not found.")

@app.route("/recipe/<int:recipe_id>")
def get_recipe(recipe_id):
    # Get recipe details
    recipe = recipes.loc[recipes["id"] == recipe_id].to_dict(orient="records")
    if not recipe:
        return jsonify({"error": "Recipe not found"}), 404
    
    recipe = recipe[0]
    # Get related reviews
    recipe_reviews = reviews.loc[reviews["recipe_id"] == recipe_id].to_dict(orient="records")
    recipe["reviews"] = recipe_reviews
    
    return jsonify(recipe)

@app.route("/current_date")
def get_current_date():
    today = datetime.today().strftime("%Y-%m-%d")
    return jsonify({"today": today})
if __name__ == "__main__":
    print("Starting SmartBite backend...")
    app.run(host="0.0.0.0", port=APP_PORT, debug=DEBUG)
