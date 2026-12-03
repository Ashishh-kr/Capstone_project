#Zomato Order Intelligence Software

An end-to-end Machine Learning Software for food delivery orders, predicting delivery time, predicting cancellation risks, understanding customer behavior, and assisting customers through  an AI-powered suppoert assistant.

## Project Overview

This project uses synthetic Zomato-style data to build an intelligent order analytics system.
The platform focuses on:
- Delivery time prediction
- Order cancellation risk prediction
- Customer segmentation
- Anomaly detection
- Restaurant recommendations
- AI-powered customer support
- Model deployment and monitoring


## Dataset: orders.csv

| Column Name | Description |
|---|---|
| order_id | Unique identifier assigned to each order |
| customer_id | Unique identifier of the customer who placed the order |
| restaurant_id | Unique identifier of the restaurant receiving the order |
| order_ts | Date and time when the order was placed |
| city | City where the order was placed |
| items | Number of items included in the order |
| order_value_inr | Total order value in Indian Rupees |
| distance_km | Distance between restaurant and delivery location in kilometers |
| prep_time_min | Time taken by the restaurant to prepare the order, in minutes |
| rider_load | Number of active orders assigned to the delivery rider |
| weather | Weather conditions at the time of delivery |
| payment_mode | Payment method used by the customer |
| promo_used | Indicates whether a promotional offer was used |
| delivery_time_min | Actual delivery time in minutes |
| cancelled | Indicates whether the order was cancelled |
| refund_issued | Indicates whether a refund was issued for the order |

