import pandas as pd
import matplotlib.pyplot as plt

#replace the dataset file path
file_path = "C:\\Users\\asus1\\PycharmProjects\\CODING-SAMURAI-INTERNSHIP-TASK\\TASK 1 SIMPLE DATA ANALYTICS - SALES DATA ANALYSIS\\Sales Dataset.xlsx"

#loading the dataset into dataframe using pandas & displaying the dataframe
df = pd.read_excel(file_path)
print("\n dataframe \n",df)

#Listing top five rows using head() in pandas
print("\n first 5 rows :\n", df.head())

#get the count of nullable row values for the dataframe at column level
nullabledf = df.isnull().sum()
print("\n count of nullable values in the column \n",nullabledf)

#renaming the column from Item_Outlet_Sales to sales
df.rename (columns = {"Item_Outlet_Sales":"Sales"}, inplace = True)
print("\n Renamed columns:\n",df.rename)

#dropping columns  Item_Visibility,Item_Weight
df.drop(["Item_Visibility","Item_Weight"],axis=1, inplace = True)
print("\n Dropped columns:\n",df.drop)

#sorting the Sales column in descending order
print("\n sorted Sales column:\n",df.sort_values(by=["Sales"],ascending=False))

#summary statistics of sales dataset
print("\n summary statistics of sales dataset \n",df.describe())

#calculating the total sales & averages sales using sum() & mean() in pandas
#converting the float value to string for printing
Total_sales = df["Sales"].sum()
avg_sales = df["Sales"].mean()
print("\n total sales \n" + str(Total_sales))
print("\n average sales price for each item \n" + str(avg_sales))

#grouping the dataset based on Item_Type to plot category level sales and this is achieved using groupby() and sum().
groupedbycategory = df.groupby("Item_Type")["Sales"].sum()
print("\n categorizing data based on each Item_type \n",groupedbycategory)

#based on above results visualizing data in bar graph
groupedbycategory.plot(kind= "bar", legend =True)

#label for x and y coordinates
plt.xlabel("Item Type")
plt.ylabel("Sales")

#plot title
plt.title("Total sales for each category on Item_Type")

#set legend position and fontsize
plt.legend(loc="upper center",fontsize = 12)
plt.show()

# Plot Pie Chart for Outlet Types
groupedbycategory.plot(kind="pie", autopct = '%1.2f%%')
plt.title("Sales distributed data based on Outlet_type")
plt.ylabel("")
plt.show()


