# ⚠️ WARNING / ADVERTENCIA — Unvalidated material

**English below / Español primero.**

---

## ES — Léase antes de usar cualquier documento de esta carpeta

Esta carpeta es un **archivo histórico**. Conserva documentos redactados durante
el desarrollo del proyecto CMFO. Se mantienen como registro de su historia, no
como resultados.

**Ninguno de estos documentos ha sido revisado por pares, verificado ni
validado.** Varios contienen afirmaciones que han sido comprobadas y resultan
**falsas**. No deben citarse como evidencia de nada.

### 🚑 Nada aquí es consejo médico, sanitario ni de seguridad

El archivo **`luz masa tiempo consolidado/Parte_5_Manifiesto_Ley_Fractal_Curacion_VIH.docx`**
describe un supuesto protocolo de curación del VIH mediante nanopartículas de oro
y extracto de algas marinas, y afirma que la replicación viral cesa a las 48 horas
y que los antirretrovirales dejan de ser necesarios.

> **Esto no está validado, no ha sido revisado y contradice la medicina
> establecida. NO actúe sobre ello. NO lo difunda como un hallazgo. NO
> suspenda ni modifique ningún tratamiento antirretroviral.**
>
> El VIH es una enfermedad tratable con terapia antirretroviral, y abandonar ese
> tratamiento pone la vida en riesgo. Si tiene dudas sobre un tratamiento,
> consulte a un profesional sanitario cualificado.
>
> No se han realizado ensayos clínicos. No existen datos de pacientes. No hay
> aprobación de ninguna agencia reguladora.

### Afirmaciones de física, comprobadas y refutadas

Los manifiestos de esta carpeta derivan masas de partículas como
$m = m_P\varphi^{-n}$ con un exponente $n$ ajustado por partícula, declaran
refutado el Modelo Estándar y proponen estructuras fractales para el código
genético. Verificaciones concretas:

- $\alpha^{-1} = 4\pi\varphi^{3}$ **no** vale $137{,}036$, sino $53{,}232$ — un
  factor $2{,}574$ de diferencia.
- Resolver $\varphi^{-n} = \alpha$ da $n = 10{,}2247$, que no es entero; un
  índice de modo no entero carece de sentido en la construcción.
- Un exponente ajustado por cada partícula es un parámetro libre por cada dato,
  es decir un ajuste de curva, no una predicción.

Véase [`../../../DIAGNOSIS.md`](../../../DIAGNOSIS.md) y
[`../claims_audit.md`](../claims_audit.md).

### Nota sobre `pruebas cmfo.docx`

Declara cerrada la «FASE-1» con un operador $\Gamma_\varphi$ reversible y una
`gamma_inverse` «validada con error < ε_machine». **No existe ninguna
`gamma_inverse` en este repositorio**, y `gamma_step`
(`bindings/python/cmfo/core/gamma_phi.py:15`) es `sin(x)` elemento a elemento.

---

## EN — Read before using anything in this folder

This folder is a **historical archive**. It preserves documents written during
the development of the CMFO project, kept as a record of that history and not as
results.

**None of these documents has been peer-reviewed, verified, or validated.**
Several contain claims that have been checked and found **false**. Nothing here
should be cited as evidence.

### 🚑 Nothing here is medical, health, or safety advice

The file **`luz masa tiempo consolidado/Parte_5_Manifiesto_Ley_Fractal_Curacion_VIH.docx`**
describes a purported HIV cure protocol using gold nanoparticles and seaweed
extract, asserting that viral replication ceases within 48 hours and that
antiretrovirals become unnecessary.

> **This is unvalidated, unreviewed, and contradicts established medicine. Do
> NOT act on it. Do NOT circulate it as a finding. Do NOT stop or alter any
> antiretroviral treatment.**
>
> HIV is treatable with antiretroviral therapy, and abandoning that treatment is
> life-threatening. If you have questions about a treatment, consult a qualified
> healthcare professional.
>
> No clinical trials were conducted. No patient data exists. No regulatory body
> has reviewed or approved any of it.

### Physics claims, checked and refuted

The manifestos here derive particle masses as $m = m_P\varphi^{-n}$ with a
per-particle fitted exponent, declare the Standard Model refuted, and propose
fractal structures for the genetic code. Specific checks:

- $\alpha^{-1} = 4\pi\varphi^{3}$ is **not** $137.036$; it is $53.232$ — a factor
  of $2.574$ off.
- Solving $\varphi^{-n} = \alpha$ gives $n = 10.2247$, not an integer, and a
  non-integer mode index is meaningless in the construction.
- A fitted exponent per particle is one free parameter per data point — curve
  fitting, not prediction.

See [`../../../DIAGNOSIS.md`](../../../DIAGNOSIS.md) and
[`../claims_audit.md`](../claims_audit.md).

### Note on `pruebas cmfo.docx`

It declares "FASE-1" closed, with a reversible $\Gamma_\varphi$ operator and a
`gamma_inverse` "validated to error < ε_machine". **No `gamma_inverse` exists
anywhere in this repository**, and `gamma_step`
(`bindings/python/cmfo/core/gamma_phi.py:15`) is elementwise `sin(x)`.

---

## Where the project's real mathematics lives

**[`docs/foundations/`](../../foundations/README.md)** — variational calculus and
spectral geometry on $T^7_\varphi$, with definitions, proofs, and an honest
[proof audit](../../foundations/PROOF_AUDIT.md) recording what holds and what
does not. That work is independent of everything in this folder and does not rely
on it.
