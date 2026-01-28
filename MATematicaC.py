import numpy as np
import pandas as pd
import gurobipy as gp
import matplotlib.pyplot as plt
import seaborn as sns
from gurobipy import GRB
#Arthur Salvatore pereira dos santos 510656
#IMPORTANTE!! 
#Para avançar em cada uma das Soluções(Otimo, inicial e busca local) Deverá fechar o grafico
#Para visualizar o teste das imagens descomentar a linha 13
# 
#np.random.seed(42)


num_navios = 25
num_bercos = 5

tempos_carregamento = np.random.randint(5, 31, size=(num_bercos, num_navios))

df_tempos = pd.DataFrame(tempos_carregamento, index=[f"Berço {i+1}" for i in range(num_bercos)],
                         columns=[f"Navio {j+1}" for j in range(num_navios)])
print("Tempos de Carregamento:")
print(df_tempos)

modelo = gp.Model("AlocacaoNavios")

x = modelo.addVars(num_bercos, num_navios, vtype=GRB.BINARY, name="x")

for j in range(num_navios):
    modelo.addConstr(gp.quicksum(x[i, j] for i in range(num_bercos)) == 1)

modelo.setObjective(gp.quicksum(tempos_carregamento[i, j] * x[i, j] for i in range(num_bercos) for j in range(num_navios)), GRB.MINIMIZE)

modelo.optimize()

if modelo.Status == GRB.OPTIMAL:
    valor_otimo = modelo.ObjVal
    print(f"\nValor da Função Objetivo (Ótima): {valor_otimo}")
else:
    print("\nO modelo não encontrou uma solução ótima.")
    exit()

solucao_otima = np.zeros((num_bercos, num_navios), dtype=int)
for i in range(num_bercos):
    for j in range(num_navios):
        if x[i, j].X >= 0.99:
            solucao_otima[i, j] = 1

def plot_solucao(df_solucao, titulo):
    plt.figure(figsize=(12, 6))
    sns.heatmap(df_solucao, annot=True, cmap="coolwarm", cbar=False, linewidths=0.5, fmt="d")
    plt.title(titulo)
    plt.xlabel("Navios")
    plt.ylabel("Berços")
    plt.show()

df_solucao_otima = pd.DataFrame(solucao_otima, index=[f"Berço {i+1}" for i in range(num_bercos)],
                                columns=[f"Navio {j+1}" for j in range(num_navios)])
print("\nSolução Ótima:")
print(df_solucao_otima)
plot_solucao(df_solucao_otima, "Solução Ótima")

def solucao_construtiva():
    solucao = np.zeros((num_bercos, num_navios), dtype=int)
    for j in range(num_navios):
        escolhido = np.random.randint(0, num_bercos)
        solucao[escolhido, j] = 1
    return solucao

solucao_ini = solucao_construtiva()
df_solucao_ini = pd.DataFrame(solucao_ini, index=[f"Berço {i+1}" for i in range(num_bercos)],
                              columns=[f"Navio {j+1}" for j in range(num_navios)])
print("\nSolução Inicial (Algoritmo Construtivo):")
print(df_solucao_ini)
plot_solucao(df_solucao_ini, "Solução Inicial")
valor_construtivo = (tempos_carregamento * solucao_ini).sum()
print(f"\nValor da Função Objetivo (Solução Inicial): {valor_construtivo}")

def busca_local(solucao):
    melhor_solucao = solucao.copy()
    melhor_custo = (tempos_carregamento * solucao).sum()
    
    for _ in range(5000):
        novo_sol = melhor_solucao.copy()
        j1, j2 = np.random.choice(num_navios, 2, replace=False)
        i1 = np.where(novo_sol[:, j1] == 1)[0][0]
        i2 = np.where(novo_sol[:, j2] == 1)[0][0]
        
        if i1 != i2:
            novo_sol[i1, j1], novo_sol[i2, j2] = 0, 0
            novo_sol[i2, j1], novo_sol[i1, j2] = 1, 1
        
        novo_custo = (tempos_carregamento * novo_sol).sum()
        if novo_custo < melhor_custo:
            melhor_solucao, melhor_custo = novo_sol, novo_custo
    
    return melhor_solucao, melhor_custo

solucao_final, valor_busca_local = busca_local(solucao_ini)
df_solucao_final = pd.DataFrame(solucao_final, index=[f"Berço {i+1}" for i in range(num_bercos)],
                                columns=[f"Navio {j+1}" for j in range(num_navios)])
print("\nSolução após Busca Local:")
print(df_solucao_final)
plot_solucao(df_solucao_final, "Solução Após Busca Local")
print(f"\nValor da Função Objetivo (Busca Local): {valor_busca_local}")

print("\nComparação dos Resultados:")
print(f"Ótimo: {valor_otimo}")
print(f"Solução Inicial: {valor_construtivo}")
print(f"Busca Local: {valor_busca_local}")
