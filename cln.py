"""Scalar Cauer construction and common reusable workflow for scikit-femm.

Keep example geometry, materials, mesh generation and reference runs outside
this module. Runnable examples are provided in examples/.
ScalarLadder stores the reduced network; build_scalar_cln constructs it using
Matsuo et al. (2018), equations (7)--(11) and (19). CLNModel connects this
construction to FEM snapshots and reduced time/frequency simulation.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import splu
from scikit_femm_mor.fem_adapter import (
    ScalarOperators, from_scikit_femm, from_scikit_femm_multiport,
    uniform_conductor_resistance, _vector,
)
from scikit_femm_mor.simulation import VoltageTrace, simulate_voltage, admittance
from scikit_femm_mor.multiport import (
    MultiportOperators, MatrixLadder, build_matrix_cln,
    simulate_multiport_voltage, multiport_admittance,
)
from scikit_femm_mor import __version__


# A fájl olvasási sorrendje:
#   ScalarLadder    -> a kész, fizikailag értelmezhető R/L létra adatai;
#   build_scalar_cln -> offline FEM-rekurzió, amely előállítja ezeket;
#   CLNModel        -> a példák által hívott közös használati felület.
# A hálózat idő-/frekvenciaválaszát a simulation modul számolja, míg a FEM
# operátorainak kinyerését és SI-normalizálását a fem_adapter végzi.


@dataclass(frozen=True)
class ScalarLadder:
    """Series R0,R2,..., shunt L1,L3,..., with explicit last-L/last-R tail.

    resistances[0] is the DC conductor resistance (sometimes called R1).
    Stored magnetic bases reconstruct a=sum(branch_current[k]*basis[:,k]).
    """
    resistances: np.ndarray
    inductances: np.ndarray
    termination: str = 'last_inductor'
    initialization: str = 'voltage'
    magnetic_basis: object = None
    diagnostics: dict | None = None

    def __post_init__(self):
        # Saját, csak olvasható együtthatóvektorok rögzítik a már felépített
        # hálózatot; későbbi hívói tömbmódosítás nem írhatja át a létrát.
        r, l = _vector(self.resistances), _vector(self.inductances)
        if self.termination not in ('last_inductor', 'last_resistor'):
            raise ValueError("Unknown ladder termination.")
        if len(r) != len(l)+(self.termination == 'last_resistor') or len(l) < 1 or np.any(r <= 0) or np.any(l <= 0):
            raise ValueError("Expected positive R/L values and matching termination.")
        object.__setattr__(self, 'resistances', r)
        object.__setattr__(self, 'inductances', l)
        if self.magnetic_basis is not None:
            # Egy oszlop egy induktor ágáramához tartozó FEM-mezőalak.
            # Ezzel később az ágáramokból visszaállítható a mágneses állapot.
            basis = np.array(self.magnetic_basis, dtype=float, copy=True)
            if basis.ndim != 2 or basis.shape[1] != len(l) or not np.all(np.isfinite(basis)):
                raise ValueError("Invalid magnetic reconstruction basis.")
            basis.setflags(write=False)
            object.__setattr__(self, 'magnetic_basis', basis)
        object.__setattr__(self, 'diagnostics', dict(self.diagnostics or {}))

    @property
    def stages(self):
        # A rendszámot a dinamikus energiatárolók száma adja; last-R esetben
        # az utolsó ellenállás nem jelent további dinamikus állapotot.
        return len(self.inductances)

    def truncate(self, stages):
        """Take a leading last-L ladder, without refitting any coefficient."""
        if isinstance(stages, bool) or not isinstance(stages, (int, np.integer)) or not 1 <= stages <= self.stages:
            raise ValueError("Requested stage count is unavailable.")
        # A bemenethez legközelebbi fokozatokat és mezőalakokat tartjuk meg.
        # A levágott rész helyett az utolsó megmaradt induktor zárja a létrát;
        # nincs új FEM-megoldás vagy az együtthatókat módosító illesztés.
        basis = None if self.magnetic_basis is None else self.magnetic_basis[:, :stages]
        return ScalarLadder(self.resistances[:stages], self.inductances[:stages], 'last_inductor', self.initialization, basis, self.diagnostics)


def build_scalar_cln(operators: ScalarOperators, stages, *, initialization='voltage', termination='last_inductor', retain_basis=True, breakdown_tolerance=1e-12):
    """Build field CLN with one sparse K factorization and up to N K solves.

    Follow Matsuo et al. (2018), (7)--(11), with energy orthogonality (19).
    Python stage n stores paper L_(2n+1) and G_(2n); R_(2n)=1/G_(2n).
    The field variables are a magnetic nodal vector a and an electric field
    represented by a source coefficient c plus a nodal correction z.

    Numerical/exact stage exhaustion returns fewer stages and a diagnostic.
    A negative norm beyond scaled roundoff raises, rather than being clipped.
    Reorthogonalization is modified Gram--Schmidt in magnetic energy, twice.
    """
    if isinstance(stages, bool) or not isinstance(stages, (int, np.integer)) or stages < 1:
        raise ValueError("stages must be a positive integer.")
    if initialization not in ('voltage', 'current') or termination not in ('last_inductor', 'last_resistor'):
        raise ValueError("Unknown initialization or termination.")
    if not np.isfinite(breakdown_tolerance) or breakdown_tolerance <= 0:
        raise ValueError("breakdown_tolerance must be positive.")

    # 1. Offline előkészítés. K a már kényszerezett mágneses operátor,
    # M a vezetőképességi operátor, q/g a fizikai kapu csatolása/normája:
    #     M a_dot + K a = q v,     i = g v - q.T a_dot.
    # A ritka K-t egyszer faktorizáljuk; minden fokozat ezt az LU-t használja.
    # Sem K-inverzt, sem M-inverzt nem képezünk.
    start = perf_counter()
    K, M, q, g = operators.K, operators.M, operators.q, operators.g
    lu = splu(K.tocsc())
    factored = perf_counter()

    # vectors: a_1,a_3,... mezőalakok; energies: L_1,L_3,... normáik;
    # electric: a hozzájuk tartozó villamos mezők (c,z) alakban;
    # conductances: G_0,G_2,..., amelyekből a végén R=1/G készül.
    # A forrásmező lehet szakadásos az anyaghatáron: nem interpoláljuk
    # folytonos csomóponti mezővé. Kezdetben e_0=forrásmező és a_-1=0.
    vectors, energies, electric, conductances = [], [], [], [g]
    previous = np.zeros(len(q)); z = np.zeros(len(q)); c = 1.
    exhausted = False
    exhausted_tail = 'last_inductor'
    solves = 0
    Q, seed = operators.conductivity_factor, operators.source_factor

    def inner(c1, z1, c2, z2):
        # 2. Vezetőképességgel súlyozott villamos skalárszorzat.
        # Q és seed már tartalmazza a kvadratúrasúlyokat és a fizikai
        # normalizálást: M=Q.T Q, q=Q.T seed, g=seed.T seed.
        # Ezért a súlyozott mező c*seed+Q*z, normája közvetlen négyzetösszeg.
        if Q is not None:
            return float((c1*seed+Q@z1)@(c2*seed+Q@z2))
        # Operátorbemenetnél Q nélkül ugyanazt a bilineáris alakot fejtjük ki
        # a [[g,q.T],[q,M]] blokk alapján; nagy blokkmátrix nem épül.
        return float(c1*c2*g+c1*(q@z2)+c2*(q@z1)+z1@(M@z2))

    for n in range(stages):
        # 3. A következő mágneses mezőalak gerjesztése, P18 (7).
        # Az első lépés mindkét indításnál a_1=K^-1(q/g): ez az egységnyi
        # egyenáramhoz tartozó mágneses mező. A kapu R_DC=1/g értéke megmarad.
        if n == 0:
            load = q/g
        elif initialization == 'voltage':
            # A teljes villamos mező vezetési terhelését osztjuk G_(2n)-nel.
            load = (c*q+M@z)/conductances[-1]
        else:
            # Fix nettó áramnál az indukált villamos korrekció nettó árama
            # nulla. A kapufeszültség kiküszöbölése M_c=M-q*q.T/g operátort
            # ad. Csak a hatását számoljuk; a sűrű q*q.T nem jön létre.
            load = (M@z-q*((q@z)/g))/conductances[-1]
        # A rekurzió a korábbi mezőhöz adja a K*delta_a=load megoldást.
        a = previous+lu.solve(load)
        solves += 1

        # 4. Kétmenetes módosított Gram--Schmidt a K-skalárszorzatban.
        # Eltávolítjuk a már felépített mezőalakok numerikusan visszaszivárgó
        # komponenseit; az osztó a régi mező saját L= a.T K a normája.
        # Az új alakot nem normáljuk egységnyire: normája lesz az induktivitás.
        for _ in range(2):
            for older, norm in zip(vectors, energies):
                a -= older*((older@(K@a))/norm)
        norm = float(a@(K@a))
        magnetic_threshold = breakdown_tolerance*energies[0] if energies else 0.
        if not np.isfinite(norm) or norm < -magnetic_threshold:
            raise ArithmeticError("Nonpositive magnetic norm; check constraints/conditioning.")
        if energies and norm <= magnetic_threshold:
            # Nincs új feloldható mágneses irány. A korábban eltett következő
            # G ellenállásként lezárja a megmaradt algebrai átvitelt (last-R).
            # Numerikus küszöbnél ez a választott felbontás szerinti kifutás.
            exhausted = True
            exhausted_tail = 'last_resistor'
            break
        if norm <= 0:
            raise ArithmeticError("The port has no resolved magnetic coupling.")

        # 5. Az AKTUÁLIS villamos mezőt még a Faraday-lépés előtt mentjük
        # az ortogonalitás későbbi méréséhez. Áramindításnál a korrekcióhoz
        # tartozó forrásegyüttható c=-q.T z/g; az első bejegyzésben a külön
        # kezelt DC-forrásmezőt tartjuk meg ugyanezen diagnosztika számára.
        if initialization == 'voltage':
            electric.append((c, z.copy()))
        else:
            electric.append((1., np.zeros(len(q))) if n == 0 else (float(-(q@z)/g), z.copy()))
        # Az új mágneses mező és normája együtt alkot egy új induktorágat.
        vectors.append(a.copy()); energies.append(norm)
        previous = a

        # 6. Faraday-rekurzió, P18 (8): e_(2n+2)=e_(2n)-a_(2n+1)/L_(2n+1).
        # A csomóponti részt módosítjuk; a szakadásos forrás külön marad.
        z = z-a/norm
        if initialization == 'current':
            # A kapuforrás korrekciója biztosítja g*c+q.T*z=0 teljesülését:
            # a belső indukált mező nem változtatja meg az előírt nettó áramot.
            c = float(-(q@z)/g)
        # 7. Az új villamos mező normája a következő G, P18 (9).
        # Az R-együtthatót ebből reciprokképzéssel kapjuk, nem illesztéssel.
        next_g = inner(c, z, c, z)
        scale = abs(c*c*g)+2*abs(c*(q@z))+abs(float(z@(M@z)))
        threshold = breakdown_tolerance*max(scale, g, 1e-300)
        if not np.isfinite(next_g) or next_g < -threshold:
            raise ArithmeticError("Negative electric norm; augmented conductivity is not PSD or conditioning failed.")
        if next_g <= threshold:
            # Elfogyott a következő vezetési irány: az éppen elkészült
            # induktor a lezárás, nincs hozzá új véges ellenállás (last-L).
            exhausted = True
            break
        if n+1 < stages or termination == 'last_resistor':
            # Következő fokozathoz vagy kért ellenállásos lezáráshoz kell G.
            # Kért last-L lezárásnál az utolsó ilyen értéket nem tároljuk.
            conductances.append(next_g)

    # 8. A ténylegesen elkészült létra összeállítása SI R/L-együtthatókból.
    # Kifutás esetén a megmaradt fizikai elem dönti el a lezárást. Last-R
    # esetben eggyel több ellenállás kell, mint induktor.
    actual_termination = exhausted_tail if exhausted else termination
    resistances = 1/np.asarray(conductances[:len(energies)+(actual_termination == 'last_resistor')])
    basis = np.column_stack(vectors)

    # 9. Normalizált energia-Gram-mátrixok mérik a számolt mezőalakok
    # ortogonalitását, P18 (19). Csak vékony bázisokból készül kis, rendszám
    # méretű sűrű mátrix; a teljes FEM-operátorokat nem sűrítjük.
    # Numerical diagnostics, not truncation-error estimators.
    gram = basis.T@(K@basis)
    normalized = gram/np.sqrt(np.outer(energies, energies))
    if Q is None:
        egram = np.array([[inner(ci, zi, cj, zj) for cj, zj in electric] for ci, zi in electric])
    else:
        fields = np.column_stack([ci*seed+Q@zi for ci, zi in electric])
        egram = fields.T@fields
    ediag = np.diag(egram)
    egram = egram/np.sqrt(np.outer(ediag, ediag))
    end = perf_counter()

    # 10. Az offline költség és a ténylegesen visszaadott tárolás rögzítése.
    # A basis_bytes nem csúcsmemória: retain_basis=False esetén a kész modell
    # nem őrzi meg a mezőbázist, bár az építés közben szükség volt rá.
    diagnostics = {'requested_stages': int(stages), 'actual_stages': len(energies), 'exhausted': exhausted,
                   'termination_requested': termination, 'factorization_seconds': factored-start, 'offline_seconds': end-start,
                   'K_solves': solves, 'magnetic_orthogonality_defect': float(abs(normalized-np.eye(len(energies))).max()),
                   'electric_orthogonality_defect': float(abs(egram-np.eye(len(energies))).max()),
                   'sparse_operator_bytes': sum(x.data.nbytes+x.indices.nbytes+x.indptr.nbytes for x in (K, M)),
                   'basis_bytes': basis.nbytes if retain_basis else 0}
    diagnostics['electric_norm_evaluation'] = 'weighted_quadrature' if Q is not None else 'augmented_operator'
    if Q is not None:
        diagnostics['quadrature_storage_bytes'] = Q.data.nbytes+Q.indices.nbytes+Q.indptr.nbytes+seed.nbytes
    # A további idő-/frekvenciaszámításhoz már elég az R/L létra. A bázis
    # opcionális, kizárólag a későbbi mezőrekonstrukcióhoz kell megtartani.
    return ScalarLadder(resistances, np.asarray(energies), actual_termination, initialization, basis if retain_basis else None, diagnostics)


@dataclass(frozen=True)
class CLNModel:
    """A fixed linear FEM operator snapshot and its scalar or matrix ladder.

    Build once, reuse for any supported voltage waveform/frequency sampling.
    No FEM solver or example-specific paths are retained in the online API.
    """
    operators: ScalarOperators | MultiportOperators
    ladder: ScalarLadder | MatrixLadder

    @classmethod
    def from_operators(cls, operators, stages, *, initialization='voltage',
                       termination='last_inductor', retain_basis=True,
                       breakdown_tolerance=1e-12):
        """Reduce caller-supplied energy/port operators of any FE geometry.

        Contract: K>0, M>=0, [[g,q.T],[q,M]]>=0, matching passive SI port.
        All essential/gauge/circuit constraints must already be resolved.
        """
        if not isinstance(operators, (ScalarOperators, MultiportOperators)):
            raise TypeError('operators must be a ScalarOperators or MultiportOperators snapshot.')
        # A három konstruktor végül ugyanide fut be: egyetlen helyen épül a
        # létra. A pillanatképet és az eredményt együtt tartjuk a modellben.
        # Skalár és mátrix esetben ugyanaz a munkafolyamat; a matematikai
        # mag a pillanatkép portdimenziójának megfelelő rekurziót kapja.
        builder = build_matrix_cln if isinstance(operators, MultiportOperators) else build_scalar_cln
        ladder = builder(operators, stages, initialization=initialization,
                                  termination=termination, retain_basis=retain_basis,
                                  breakdown_tolerance=breakdown_tolerance)
        return cls(operators, ladder)


    @classmethod
    def from_current_operators(cls, operators, stages, **options):
        """Build a PI20 magnetic-current CLN without a fictitious DC resistor."""
        # A fizikai áram és a Neumann-határterhelés fluxusduális portot ad.
        # Ehhez külön áramindítás tartozik, de a belépési pont ugyanaz a modell.
        from scikit_femm_mor.magnetic_ports import build_current_cln
        return build_current_cln(operators, stages, **options)



    @classmethod
    def from_scikit_femm(cls, problem, stages, *, port=None, ports=None, dirichlet_dofs,
                         initialization='voltage', termination='last_inductor',
                         retain_basis=True, breakdown_tolerance=1e-12):
        """Reduce a prepared static linear scikit-femm problem, without mutation."""
        # A FEM-adapter saját operátormásolatot készít a megadott peremfeltétel-
        # térképpel és fizikai kapuval, majd a közös rekurziónak adja át.
        if port is not None and ports is not None:
            raise ValueError('Supply either port or ports, not both.')
        operators = (from_scikit_femm(problem, port=port, dirichlet_dofs=dirichlet_dofs)
                     if ports is None else from_scikit_femm_multiport(problem, ports=ports, dirichlet_dofs=dirichlet_dofs))
        return cls.from_operators(operators, stages, initialization=initialization,
                                  termination=termination, retain_basis=retain_basis,
                                  breakdown_tolerance=breakdown_tolerance)

    @classmethod
    def from_solver(cls, solver, stages, *, port=None, ports=None, initialization='voltage',
                    termination='last_inductor', retain_basis=True,
                    breakdown_tolerance=1e-12):
        """Use a prepared solver's actual problem and Dirichlet map.

        This function intentionally does not call prepare_step or solve on a
        caller-owned solver. Prepare your own model first through its API.
        """
        if not hasattr(solver, 'D'):
            raise ValueError('Prepare the solver before reducing its model.')
        # Pontosan a referencia-solver által használt Dirichlet-szabadságfokokat
        # vesszük át; a hívó solverének állapotát nem léptetjük tovább.
        return cls.from_scikit_femm(solver.problem, stages, port=port, ports=ports,
                                    dirichlet_dofs=solver.D, initialization=initialization,
                                    termination=termination, retain_basis=retain_basis,
                                    breakdown_tolerance=breakdown_tolerance)

    def truncate(self, stages):
        """Reuse the leading basis/coefficients with an explicit last-L tail."""
        # A FEM-pillanatkép közös marad, csak a redukált létra rövidül.
        return type(self)(self.operators, self.ladder.truncate(stages))

    def reconstruct_potential(self, branch_currents, *, full=True):
        """Reconstruct native A_z coefficients using the retained magnetic basis."""
        from scikit_femm_mor.outputs import reconstruct_potential
        return reconstruct_potential(self, branch_currents, full=full)

    def reduce_quadratic_output(self, evaluator, *, names):
        """Prepare small force/torque forms from a fixed native FEM evaluator."""
        from scikit_femm_mor.outputs import reduce_quadratic_output
        return reduce_quadratic_output(self, evaluator, names=names)

    def magnetic_energy_output(self):
        """Return the reduced linear stored-energy form [J]."""
        from scikit_femm_mor.outputs import magnetic_energy_output
        return magnetic_energy_output(self)

    def joule_loss_model(self):
        """Prepare material-resolved physical conduction-loss forms [W]."""
        from scikit_femm_mor.outputs import joule_loss_model
        return joule_loss_model(self)

    def simulate_voltage(self, times, voltage, *, source_resistance=0., initial_currents=None):
        """Simulate total terminal current for volts sampled in seconds."""
        # Online lépés: csak a kis hálózat induktoráramai fejlődnek. A külső
        # forrásellenállás külön elem, nem helyettesíti a létra R_DC tagját.
        simulator = simulate_multiport_voltage if isinstance(self.ladder, MatrixLadder) else simulate_voltage
        return simulator(self.ladder, times, voltage, source_resistance=source_resistance,
                                initial_currents=initial_currents)

    def admittance(self, frequencies, *, source_resistance=0.):
        """Evaluate complex terminal admittance in siemens, frequencies in Hz."""
        # Ugyanaz a létra adja I_hat/V_hat értékét exp(+j*omega*t)
        # csúcsértékű fázorokkal; itt sincs új FEM-megoldás.
        evaluator = multiport_admittance if isinstance(self.ladder, MatrixLadder) else admittance
        return evaluator(self.ladder, frequencies, source_resistance=source_resistance)

    def estimate_harmonic_error(self, frequencies, *, stages,
                                termination='last_inductor', voltage=1.,
                                source_resistance=0.):
        """Apply the 2022 L2EP field-norm estimator to a shorter ladder.

        Build at least one extra stage offline. This estimates a harmonic
        field error under the paper's hypotheses, not terminal-current error.
        """
        # A következő fokozat ismert együtthatója adja a komplementer mező
        # normáját. A becslő maga az error modulban, a rekurziótól külön él.
        from scikit_femm_mor.error import estimate_harmonic_error
        return estimate_harmonic_error(self.ladder, frequencies, stages=stages,
                                       termination=termination, voltage=voltage,
                                       source_resistance=source_resistance)

    def estimate_transient_error(self, times, voltage, *, stages, source_resistance=0.):
        """2024 scalar/matrix time-averaged electric-field error bound.

        Runs a shorter last-L model with zero initial magnetic state and one
        extra known R block. The instantaneous indicator is not a bound.
        """
        from scikit_femm_mor.error import estimate_transient_error
        return estimate_transient_error(self.ladder, times, voltage, stages=stages,
                                        source_resistance=source_resistance)


__all__ = ['CLNModel', 'ScalarOperators', 'ScalarLadder', 'VoltageTrace',
           'MultiportOperators', 'MatrixLadder', 'build_matrix_cln', 'from_scikit_femm_multiport',
           'from_scikit_femm', 'build_scalar_cln', 'simulate_voltage', 'admittance',
           'uniform_conductor_resistance', '__version__']
