from data_loader import load_and_prepare_data, validate_data
from chatbot import answer_question

df = load_and_prepare_data("data/raw_data.xlsx")


#result = answer_question("Top 5 zonas con mejor penetración de leads", df)
#print(result)

#result2 = answer_question("zonas con más pedidos perfectos", df)
#print(result2)

result3 = answer_question("mayor margen en mexico", df)
print(result3)

#result4 = answer_question("comparar zonas wealthy vs non wealthy", df)
#print(result4)              

#result5 = answer_question("tendencia de lead penetration en Quito", df)
#print(result5)