import numpy as np

# --- Definisi Fungsi ---
# Sistem persamaan f(x,y) = 0
def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

# Fungsi iterasi untuk Metode Titik Tetap (NIMx = 1)
# g1A berasal dari f1: x = sqrt(10 - xy)
def g1A(x, y):
    val = 10 - x*y
    if val < 0:
        # Menangani kasus akar negatif dengan mengembalikan nilai NaN (Not a Number)
        return np.nan 
    return np.sqrt(val)

# g2B berasal dari f2: y = sqrt((57 - y) / (3x))
def g2B(x, y):
    if x == 0:
        return np.nan # Menghindari pembagian dengan nol
    val = (57 - y) / (3 * x)
    if val < 0:
        return np.nan
    return np.sqrt(val)

# Jacobian untuk Metode Newton-Raphson
def jacobian(x, y):
    # J = [[df1/dx, df1/dy], [df2/dx, df2/dy]]
    return np.array([
        [2*x + y, x],
        [3*y**2, 1 + 6*x*y]
    ])

# --- Implementasi Metode Numerik ---

def metode_jacobi(x0, y0, tol, max_iter):
    print("\n--- METODE JACOBI ---")
    print("-------------------------------------------------------------------------")
    print("Iterasi\t  x\t\t  y\t\t  Galat Relatif")
    print("-------------------------------------------------------------------------")
    x, y = x0, y0
    for i in range(max_iter):
        x_prev, y_prev = x, y
        
        # Hitung nilai baru menggunakan nilai dari iterasi sebelumnya
        x_new = g1A(x_prev, y_prev)
        y_new = g2B(x_prev, y_prev)
        
        # Cek jika ada hasil NaN (Not a Number) yang menandakan divergensi/error
        if np.isnan(x_new) or np.isnan(y_new):
            print(f"{i+1}\t  {x_new:.6f}\t\t  {y_new:.6f}\t\t  DIVERGEN")
            print("Analisis: Iterasi dihentikan karena menghasilkan nilai tidak valid (akar negatif).")
            return

        # Hitung galat relatif
        error = np.sqrt((x_new - x_prev)**2 + (y_new - y_prev)**2)
        
        print(f"{i+1}\t  {x_new:.6f}\t\t  {y_new:.6f}\t\t  {error:.8f}")
        
        if error < tol:
            print("\nAnalisis: Konvergensi tercapai.")
            print(f"Solusi: x = {x_new:.6f}, y = {y_new:.6f}")
            print(f"Jumlah Iterasi: {i+1}")
            return
            
        x, y = x_new, y_new
        
    print("\nAnalisis: Gagal konvergen setelah", max_iter, "iterasi.")

def metode_seidel(x0, y0, tol, max_iter):
    print("\n--- METODE GAUSS-SEIDEL ---")
    print("-------------------------------------------------------------------------")
    print("Iterasi\t  x\t\t  y\t\t  Galat Relatif")
    print("-------------------------------------------------------------------------")
    x, y = x0, y0
    for i in range(max_iter):
        x_prev, y_prev = x, y
        
        # Hitung x baru, lalu langsung gunakan x baru untuk menghitung y baru
        x_new = g1A(x_prev, y_prev)
        # Perbedaan utama dari Jacobi: menggunakan x_new
        y_new = g2B(x_new, y_prev) 
        
        if np.isnan(x_new) or np.isnan(y_new):
            print(f"{i+1}\t  {x_new:.6f}\t\t  {y_new:.6f}\t\t  DIVERGEN")
            print("Analisis: Iterasi dihentikan karena menghasilkan nilai tidak valid.")
            return

        error = np.sqrt((x_new - x_prev)**2 + (y_new - y_prev)**2)
        
        print(f"{i+1}\t  {x_new:.6f}\t\t  {y_new:.6f}\t\t  {error:.8f}")
        
        if error < tol:
            print("\nAnalisis: Konvergensi tercapai.")
            print(f"Solusi: x = {x_new:.6f}, y = {y_new:.6f}")
            print(f"Jumlah Iterasi: {i+1}")
            return
            
        x, y = x_new, y_new
        
    print("\nAnalisis: Gagal konvergen setelah", max_iter, "iterasi.")

def metode_newton_raphson(x0, y0, tol, max_iter):
    print("\n--- METODE NEWTON-RAPHSON ---")
    print("-------------------------------------------------------------------------")
    print("Iterasi\t  x\t\t  y\t\t  Galat Relatif")
    print("-------------------------------------------------------------------------")
    v = np.array([x0, y0])
    for i in range(max_iter):
        v_prev = v
        
        # Matriks Jacobian J(v)
        J = jacobian(v[0], v[1])
        # Vektor F(v)
        F = np.array([f1(v[0], v[1]), f2(v[0], v[1])])
        
        # Hitung delta v: J * delta_v = -F  => delta_v = J_inv * -F
        delta_v = np.linalg.solve(J, -F)
        
        # Update v
        v = v_prev + delta_v
        
        error = np.linalg.norm(delta_v)
        
        print(f"{i+1}\t  {v[0]:.6f}\t\t  {v[1]:.6f}\t\t  {error:.8f}")

        if error < tol:
            print("\nAnalisis: Konvergensi tercapai dengan sangat cepat.")
            print(f"Solusi: x = {v[0]:.6f}, y = {v[1]:.6f}")
            print(f"Jumlah Iterasi: {i+1}")
            return
            
    print("\nAnalisis: Gagal konvergen setelah", max_iter, "iterasi.")

def metode_secant(x0, y0, tol, max_iter, h=1e-6):
    print("\n--- METODE SECANT (QUASI-NEWTON) ---")
    print("-------------------------------------------------------------------------")
    print("Iterasi\t  x\t\t  y\t\t  Galat Relatif")
    print("-------------------------------------------------------------------------")
    v = np.array([x0, y0])
    for i in range(max_iter):
        v_prev = v
        
        # Aproksimasi Jacobian secara numerik
        J_approx = np.zeros((2, 2))
        f_v = np.array([f1(v[0], v[1]), f2(v[0], v[1])])
        
        # Turunan parsial terhadap x
        f_v_dx = np.array([f1(v[0] + h, v[1]), f2(v[0] + h, v[1])])
        J_approx[:, 0] = (f_v_dx - f_v) / h
        
        # Turunan parsial terhadap y
        f_v_dy = np.array([f1(v[0], v[1] + h), f2(v[0], v[1] + h)])
        J_approx[:, 1] = (f_v_dy - f_v) / h
        
        # Hitung delta v
        try:
            delta_v = np.linalg.solve(J_approx, -f_v)
        except np.linalg.LinAlgError:
            print("Analisis: Gagal karena matriks singular.")
            return

        v = v_prev + delta_v
        error = np.linalg.norm(delta_v)

        print(f"{i+1}\t  {v[0]:.6f}\t\t  {v[1]:.6f}\t\t  {error:.8f}")

        if error < tol:
            print("\nAnalisis: Konvergensi tercapai, sedikit lebih lambat dari Newton-Raphson.")
            print(f"Solusi: x = {v[0]:.6f}, y = {v[1]:.6f}")
            print(f"Jumlah Iterasi: {i+1}")
            return
            
    print("\nAnalisis: Gagal konvergen setelah", max_iter, "iterasi.")


# --- Eksekusi Program ---
if __name__ == "__main__":
    x_initial = 1.5
    y_initial = 3.5
    tolerance = 0.000001
    max_iterations = 100
    
    # Menjalankan setiap metode
    metode_jacobi(x_initial, y_initial, tolerance, max_iterations)
    print("\n" + "="*75 + "\n")
    metode_seidel(x_initial, y_initial, tolerance, max_iterations)
    print("\n" + "="*75 + "\n")
    metode_newton_raphson(x_initial, y_initial, tolerance, max_iterations)
    print("\n" + "="*75 + "\n")
    metode_secant(x_initial, y_initial, tolerance, max_iterations)