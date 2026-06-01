"""
core/model.py

Classe MultinomialCalibrado compartilhada entre 03_treinar.py e 04_sinais.py.
Precisa estar em um modulo fixo (nao __main__) para joblib serializar corretamente.
"""

import numpy as np
import pandas as pd


class MultinomialCalibrado:
    """
    Wrapper que encapsula o pipeline multinomial + calibrador Platt opcional.
    Expoe predict_proba() com saida padronizada [P(home), P(draw), P(away)].
    Salvo como objeto unico no joblib.
    """

    def __init__(self, pipe, platt=None):
        self.pipe  = pipe    # Pipeline sklearn (imputer + scaler + LR multinomial)
        self.platt = platt   # LogisticRegression calibrador, ou None

    @property
    def classes_(self):
        return self.pipe.named_steps["lr"].classes_

    def predict_proba(self, X):
        raw     = self.pipe.predict_proba(X)
        classes = self.classes_

        out = np.zeros((len(X), 3))
        for i, cls in enumerate(classes):
            idx = int(cls)
            if 0 <= idx <= 2:
                out[:, idx] = raw[:, i]

        if self.platt is not None:
            platt_proba   = self.platt.predict_proba(out)
            platt_classes = self.platt.classes_
            out_cal = np.zeros((len(out), 3))
            for i, cls in enumerate(platt_classes):
                idx = int(cls)
                if 0 <= idx <= 2:
                    out_cal[:, idx] = platt_proba[:, i]
            out = out_cal

        total = out.sum(axis=1, keepdims=True)
        return out / np.where(total == 0, 1.0, total)


def predict_proba_binario(model_tuple, X):
    """
    Aplica modelo binario (selected_cols, pipeline, platt) a X.
    Retorna array 1D com P(classe=1) para cada linha.
    """
    selected_cols, pipe, platt = model_tuple
    X_sel = pd.DataFrame(
        {col: X[col] if col in X.columns else np.nan for col in selected_cols},
        index=X.index,
    )
    p = pipe.predict_proba(X_sel)[:, 1]
    if platt is not None:
        p = platt.predict_proba(p.reshape(-1, 1))[:, 1]
    return np.clip(p, 0, 1)
