# CreditWise Loan System

## Project Overview

CreditWise Loan System is a Machine Learning-based loan approval prediction system designed to help financial institutions make faster, more consistent, and data-driven loan approval decisions.

The system analyses applicant details, financial information, and credit history to predict whether a loan application should be **Approved (1) or Rejected (0)**.

## Problem Statement

SecureTrust Bank is a mid-sized financial company offering personal and home loans across urban and rural regions of India.

Previously, the bank relied on a manual verification process in which loan officers evaluated applications by checking income proofs, employment details, credit history, and other documents.

This process was time-consuming, biased, and inconsistent, resulting in two major problems:

1. Good customers sometimes get rejected, leading to loss of business.
2. High-risk customers sometimes get approved, leading to financial losses.

To address these challenges, the bank wants to introduce an intelligent loan approval system powered by Machine Learning.

The system will analyse historical loan application data and predict whether a loan should be approved or rejected before final human verification.

## Project Objectives

- Automate the loan approval prediction process.
- Analyse applicant financial and personal information.
- Identify patterns from historical loan application records.
- Reduce inconsistent and biased decisions.
- Help identify potentially high-risk loan applications.
- Provide fast and accurate predictions to support loan officers.

## Dataset Description

Each row in the dataset represents a loan applicant and contains multiple attributes describing their personal, financial, and credit information.

### Dataset Features

| Feature | Description |
|---|---|
| Applicant_ID | Unique applicant ID |
| Applicant_Income | Monthly income of applicant |
| Coapplicant_Income | Monthly income of co-applicant |
| Employment_Status | Salaried / Self-Employed / Business |
| Age | Applicant age |
| Marital_Status | Married / Single |
| Dependents | Number of dependents |
| Credit_Score | Credit bureau score |
| Existing_Loans | Number of already running loans |
| DTI_Ratio | Debt-to-Income ratio |
| Savings | Savings balance |
| Collateral_Value | Value of collateral provided |
| Loan_Amount | Loan amount requested |
| Loan_Term | Loan duration in months |
| Loan_Purpose | Home / Education / Personal / Business |
| Property_Area | Urban / Semi-Urban / Rural |
| Education_Level | Graduate / Postgraduate / Undergraduate |
| Gender | Male / Female |
| Employer_Category | Govt / Private / Self |
| Loan_Approved | Target variable: 1 = Approved, 0 = Rejected |
