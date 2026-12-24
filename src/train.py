import numpy as np
import pandas as pd

URL="data/raw/hotel_bookings.csv"

df=pd.read_csv(URL)

print("-----------Informacion del dataset-----------")
print("Forma: ",df.shape)
print("Nulos: ",df.isnull().sum())
print("\nTipos de columnas")
print(df.info())
print("\nDuplicados")
print(df.duplicated().sum())
print(df)

#Feature engineering
df["Total_guests"]=df["adults"]+ df["children"]+df["babies"]

#Columnas a incluir como datos
cols_numericas=["lead_time","arrival_date_year","arrival_date_week_number",
                "arrival_date_day_of_month","stays_in_weekend_nights",""
                "stays_in_week_nights","adults","children","babies",
                "is_repeated_guest","previous_cancellations","previous_bookings_not_canceled",
                "booking_changes","agent","company","days_in_waiting_list","adr",
                "required_car_parking_spaces","total_of_special_requests"]

cols_categoricas=["hotel","arrival_date_month","meal","country","market_segment",
                  "distribution_channel","reserved_room_type","assigned_room_type",
                  "deposit_type","customer_type"]