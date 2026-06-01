@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ================================================================
echo  Pipeline Apostas Argentina Primera Nacional — %date% %time%
echo ================================================================

echo.
echo [1/6] Coletando dados (matchlist + odds + Sofascore)...
python src\01_coletar.py --dias-futuros 3 --force-odds --limite-sofascore 200
if %errorlevel% neq 0 (
    echo  ERRO na coleta. Verifique a conexao e tente novamente.
    pause & exit /b 1
)

echo.
echo [2/6] Coletando ratings de jogadores (lineups pos-jogo)...
python src\05_coletar_ratings.py
if %errorlevel% neq 0 (
    echo  AVISO: falha na coleta de ratings. Continuando sem atualizar ELO.
)

echo.
echo [3/6] Processando features...
python src\02_processar.py
if %errorlevel% neq 0 (
    echo  ERRO no processamento.
    pause & exit /b 1
)

echo.
echo [4/6] Calculando medias moveis de rating (ELO jogadores)...
python src\06_elo_jogadores.py
if %errorlevel% neq 0 (
    echo  AVISO: falha no ELO. Continuando com modelo base.
)

echo.
echo [5/6] Treinando modelos 1X2 (base + ELO)...
python src\03_treinar.py --skip-binarios
if %errorlevel% neq 0 (
    echo  ERRO no treino base.
    pause & exit /b 1
)
python src\03_treinar_elo.py
if %errorlevel% neq 0 (
    echo  AVISO: falha no treino ELO. Radar usara modelo base.
)

echo.
echo [6/6] Gerando e enviando sinais...
python src\04_sinais.py --ev-threshold 0.80 --kelly-fraction 0.175 --max-stake-pct 0.05 --exclusivo --enviar
if %errorlevel% neq 0 (
    echo  ERRO ao gerar sinais.
    pause & exit /b 1
)

echo.
echo ================================================================
echo  Concluido em %time%
echo ================================================================
pause
