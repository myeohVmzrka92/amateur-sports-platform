# Amateur Sports Platform - Testing Guide

## For Instructor Review

This document provides step-by-step instructions for testing the Amateur Sports Platform.

---

## Option A: Testing on Streamlit Cloud (Recommended)

### Prerequisites
- A web browser (Chrome, Firefox, or Edge)
- Internet connection

### Steps

1. **Access the Application**
   - Open your browser and go to: **https://streamlit.io/cloud**
   - Sign in with your GitHub account

2. **Find the Deployed App**
   - Click **"My apps"** in the top navigation
   - Select **"amateur-sports-platform"** from the list
   - The app will open at: `https://share.streamlit.io/your-username/amateur-sports-platform`

3. **Test Login with Admin Accounts**

   Use any of these three test accounts:

   | Role | Email | Password |
   |------|-------|----------|
   | Athlete | `athlete@test.com` | `1234567890` |
   | Brand | `brand@test.com` | `1234567890` |
   | Academy | `academy@test.com` | `1234567890` |

   **To log in:**
   - Click **"Sign In"** on the landing page
   - Select your account type (Athlete, Brand, or Academy)
   - Enter the email and password from the table above
   - Click **"Sign In"**

4. **Test New User Signup**
   - Click **"Sign Up"** on the landing page
   - Select an account type
   - Fill in all required fields (name, email, password)
   - Enter a password and confirm it
   - Click **"Create Account"**
   - You can then log in with your new credentials

---

## Option B: Testing on Local Machine

### Prerequisites
- Python 3.10 or higher installed
- Git installed
- Terminal/Command Prompt access

### Steps

1. **Clone the Repository**

   Open your terminal and run:
   ```bash
   git clone https://github.com/myeohVmzrka92/amateur-sports-platform.git
   cd amateur-sports-platform
   ```

2. **Create a Virtual Environment**

   ```bash
   python -m venv .venv
   ```

3. **Activate the Virtual Environment**

   - **Windows:**
     ```bash
     .venv\Scripts\activate
     ```
   - **macOS/Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

5. **Configure Secrets**

   Create a `.streamlit` folder and a `secrets.toml` file:
   ```bash
   mkdir -p .streamlit
   ```

   Create `.streamlit/secrets.toml` with:
   ```toml
   AUTH_SECRET = "ee2a53798f2ac7d5bbae2947dfbe3ce761e48a14cd49d9ac3e1a97d608acaf7d"
   TEST_EMAIL_ATHLETE = "athlete@test.com"
   TEST_EMAIL_BRAND = "brand@test.com"
   TEST_EMAIL_ACADEMY = "academy@test.com"
   TEST_PASSWORD_HASH_ATHLETE = "$2b$12$6LFYRhJvOLdJ2rWE1pH1aemDLyLwXBEmCvZwkMban2f5UAjLIo/Fm"
   TEST_PASSWORD_HASH_BRAND = "$2b$12$e46/W1wFy1ia79szUxZ9Vex7oxaVW0FLApvNGIV1vTX3.xjI7HeF."
   TEST_PASSWORD_HASH_ACADEMY = "$2b$12$fk1CQ3ZTJtHjDHQvEu/FrOQoVoTYfPtQyAO4Z0zOvDdCJ2EepCZ.G"
   ```

6. **Run the Application**

   ```bash
   streamlit run app.py --server.port 8502
   ```

7. **Access the Application**
   - Open your browser
   - Go to: **http://localhost:8502**

8. **Test Login**
   - Use the same test accounts as Option A (above)

---

## Test Scenarios

### 1. Authentication Test
- [ ] Landing page loads correctly
- [ ] Sign In form accepts credentials
- [ ] Sign Up form creates new account
- [ ] Invalid credentials show error message
- [ ] All three account types (Athlete, Brand, Academy) work

### 2. Dashboard Test
- [ ] After login, dashboard shows user-specific content
- [ ] Navigation between pages works
- [ ] ML pipeline executes and shows results

### 3. New User Test
- [ ] Click "Sign Up"
- [ ] Fill in all fields
- [ ] Create account successfully
- [ ] Log in with new credentials
- [ ] Log out and log back in

---

## Troubleshooting

### "Page not loading" or blank screen
- Wait 10-20 seconds for Streamlit to fully load
- Try refreshing the page
- Check your internet connection

### "Invalid credentials" error
- Use exact email and password from the test accounts table
- Password is: `1234567890` (10 characters)
- Check for extra spaces before/after

### "Module not found" error during local setup
- Make sure you activated the virtual environment
- Run: `pip install -r requirements.txt`

---

## Application Overview

The Amateur Sports Platform is a Streamlit-based dashboard application featuring:

- **Multi-role authentication** (Athlete, Brand, Academy)
- **ML-powered analytics** using K-Means clustering and XGBoost
- **Synthetic athlete data** for demonstration
- **SHAP explainability** for model predictions

### Technology Stack
- **Frontend:** Streamlit (Python web framework)
- **ML:** scikit-learn, XGBoost, SHAP
- **Auth:** bcrypt password hashing, HMAC-SHA256 session tokens
- **Testing:** Playwright E2E tests

---

## Contact

If you encounter issues, please check:
1. The GitHub repository: https://github.com/myeohVmzrka92/amateur-sports-platform
2. The deployed Streamlit app URL provided after deployment
