import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import export_graphviz
from sklearn.metrics import accuracy_score
import graphviz

def obter_escolha(prompt, opcoes):
    print(prompt)
    for i, opcao in enumerate(opcoes):
        print(f"  {i + 1}: {opcao}")
    
    while True:
        try:
            escolha_num = int(input("Digite o número da sua escolha: "))
            if 1 <= escolha_num <= len(opcoes):
                return opcoes[escolha_num - 1]
            else:
                print("Opção inválida. Por favor, tente novamente.")
        except ValueError:
            print("Entrada inválida. Por favor, digite um número.")

try:
    df = pd.read_csv('dados_jogos.csv', sep=';')
except FileNotFoundError:
    print("Erro: O arquivo 'dados_jogos.csv' não foi encontrado.")
    exit()

print("--- Dados carregados do arquivo CSV (versão enriquecida) ---")
print(df.head())
print("-" * 60)

df['genero_match'] = (df['genero_preferido'] == df['genero_jogo']).astype(int)

X = df.drop('gostou', axis=1)
y = df['gostou']

X_encoded = pd.get_dummies(X)

X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, random_state=42)

model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)
print("\nModelo RandomForest treinado com sucesso!")

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"A precisão do modelo é: {accuracy * 100:.2f}%")

tree_to_visualize = model.estimators_[0]

dot_data = export_graphviz(tree_to_visualize,
                           out_file=None,
                           feature_names=X_encoded.columns,
                           class_names=['Nao Gostou', 'Gostou'],
                           filled=True,
                           rounded=True,
                           special_characters=True)

graph = graphviz.Source(dot_data)
graph.render("recomendacao_jogo_floresta_tree")
print("\nVisualização salva como 'recomendacao_jogo_floresta_tree.png'")

print("\n--- FAZENDO UMA NOVA RECOMENDAÇÃO ---")
print("Por favor, forneça os dados do usuário e do jogo.")

opcoes_genero = sorted(df['genero_preferido'].unique())
opcoes_estilo = sorted(df['estilo_preferido'].unique())
opcoes_tempo = sorted(df['tempo_disponivel'].unique())
opcoes_estilo_jogo = sorted(df['estilo_jogo'].unique())
opcoes_complexidade_jogo = sorted(df['complexidade_jogo'].unique())

genero_pref_usuario = obter_escolha("\nQual o seu gênero de jogo preferido?", opcoes_genero)
estilo_pref_usuario = obter_escolha("\nQual seu estilo de jogo preferido?", opcoes_estilo)
tempo_disp_usuario = obter_escolha("\nQuanto tempo você tem disponível para jogar?", opcoes_tempo)

print("\n--- Agora, sobre o jogo a ser recomendado ---")
genero_do_jogo = obter_escolha("Qual o gênero do jogo?", opcoes_genero)
estilo_do_jogo = obter_escolha("Qual o estilo do jogo?", opcoes_estilo_jogo)
complexidade_do_jogo = obter_escolha("Qual a complexidade do jogo?", opcoes_complexidade_jogo)

nova_recomendacao = {
    'genero_preferido': [genero_pref_usuario],
    'estilo_preferido': [estilo_pref_usuario],
    'tempo_disponivel': [tempo_disp_usuario],
    'genero_jogo': [genero_do_jogo],
    'estilo_jogo': [estilo_do_jogo],
    'complexidade_jogo': [complexidade_do_jogo]
}
novo_jogador_df = pd.DataFrame(nova_recomendacao)

novo_jogador_df['genero_match'] = (novo_jogador_df['genero_preferido'] == novo_jogador_df['genero_jogo']).astype(int)

novo_jogador_encoded = pd.get_dummies(novo_jogador_df)
novo_jogador_final = novo_jogador_encoded.reindex(columns=X_encoded.columns, fill_value=0)

recomendacao = model.predict(novo_jogador_final)
probabilidade = model.predict_proba(novo_jogador_final)

resultado_texto = "SIM, o usuário provavelmente vai gostar!" if recomendacao[0] == 1 else "NÃO, o usuário provavelmente não vai gostar."
prob_gostar = probabilidade[0][1]
prob_nao_gostar = probabilidade[0][0]

print("\n--- RESULTADO DA PREVISÃO ---")
print(f"Recomendação: {resultado_texto}")
print(f"Confiança (Probabilidade de gostar): {prob_gostar*100:.2f}%")
print(f"Confiança (Probabilidade de não gostar): {prob_nao_gostar*100:.2f}%")