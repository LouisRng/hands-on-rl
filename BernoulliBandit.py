import numpy as np
import matplotlib.pyplot as plt

class BernoulliBandit:
    '''伯努利多臂老虎机，输入K表示拉杆个数'''
    def __init__(self, K):
        self.probs = np.random.uniform(size=K)
        self.best_idx = np.argmax(self.probs)
        self.best_prob = self.probs[self.best_idx]
        self.K = K

    def step(self, k):
        if np.random.rand() < self.probs[k]:
            return 1
        else:
            return 0
        
# np.random.seed(1)
# K = 10
# bandit_10_arm = BernoulliBandit(K)
# print("随机生成了一个%d臂伯努利老虎机" % K)
# print("获奖概率最大的拉杆是%d号，获奖概率为%.4f" % (bandit_10_arm.best_idx, bandit_10_arm.best_prob))

class Solver:
    def __init__(self, bandit):
        self.bandit = bandit
        self.counts = np.zeros(self.bandit.K)
        self.regret = 0
        self.actions = []
        self.regrets = []

    def update_regret(self, k):
        self.regret += self.bandit.best_prob - self.bandit.probs[k]
        self.regrets.append(self.regret)

    def run_one_step(self):
        # 返回当前动作选择哪一根拉杆，由每个具体的策略实现
        raise NotImplementedError

    def run(self, num_steps):
        for _ in range(num_steps):
            k = self.run_one_step() # 根据策略选择拉动哪个杆
            self.counts[k] += 1
            self.actions.append(k)
            self.update_regret(k)

class EpsilonGreedy(Solver):
    '''epsilon贪婪算法，继承Solver类'''
    def __init__(self, bandit, epsilon=0.01, init_prob=1.0):
        super(EpsilonGreedy, self).__init__(bandit)
        self.epsilon = epsilon
        self.estimates = np.array([init_prob] * self.bandit.K)

    def run_one_step(self):
        if np.random.random() < self.epsilon:
            k = np.random.randint(0, self.bandit.K)
        else:
            k = np.argmax(self.estimates)
        r = self.bandit.step(k)
        self.estimates[k] += 1. / (self.counts[k] + 1) * (r - self.estimates[k])
        return k
       
def plot_results(solvers, solver_names):
    '''生成累积懊悔随时间变化的图像。输入solvers是一个列表，列表中的
    每个元素是一种特定的策略。而sovler_names也是一个列表，存储每个策略的名称'''
    for idx, solver in enumerate(solvers):
        time_list = range(len(solver.regrets))
        plt.plot(time_list, solver.regrets, label=solver_names[idx])
    plt.xlabel('Time steps')
    plt.ylabel('Cumulative regrets')
    plt.title('%d-armed bandit' % solvers[0].bandit.K)
    plt.legend()
    plt.show()

# np.random.seed(1)
# epsilon_greedy_solver = EpsilonGreedy(bandit_10_arm, epsilon=0.01)
# epsilon_greedy_solver.run(5000)
# print('epsilon-贪婪算法的累积懊悔为: ', epsilon_greedy_solver.regret)
# plot_results([epsilon_greedy_solver], ["EpsilonGreedy"])

# np.random.seed(0)
# epsilons = [1e-4, 0.01, 0.1, 0.25, 0.5]
# epsilon_greedy_solver_list = [EpsilonGreedy(bandit_10_arm, epsilon=e) for e in epsilons]
# epsilon_greedy_solver_names = ["epsilon={}".format(e) for e in epsilons]
# for solver in epsilon_greedy_solver_list:
#     solver.run(5000)

# plot_results(epsilon_greedy_solver_list, epsilon_greedy_solver_names)

class DecayingEpsilonGreedy(Solver):
    '''epsilon值随时间衰减的epsilon-贪婪算法，继承Solver类'''
    def __init__(self, bandit, init_prob=1.0):
        super(DecayingEpsilonGreedy, self).__init__(bandit)
        self.estimates = np.array([init_prob] * self.bandit.K)
        self.total_count = 0

    def run_one_step(self):
        self.total_count += 1
        if np.random.random() < 1 / self.total_count:
            k = np.random.randint(0, self.bandit.K)
        else:
            k = np.argmax(self.estimates)

        r = self.bandit.step(k)
        self.estimates[k] += 1. / (self.counts[k] + 1) * (r - self.estimates[k])

        return k

# np.random.seed(1)
# decaying_epsilon_greedy_solver = DecayingEpsilonGreedy(bandit_10_arm)
# decaying_epsilon_greedy_solver.run(5000)
# print('epsilon值衰减的贪婪算法的累积懊悔为: ', decaying_epsilon_greedy_solver.regret)
# plot_results([decaying_epsilon_greedy_solver], ["DecayingEpsilonGreedy"])

class UCB(Solver):
    '''UCB算法，继承Solver类'''
    def __init__(self, bandit, coef, init_prob=1.0):
        super(UCB, self).__init__(bandit)
        self.total_count = 0
        self.estimates = np.array([init_prob] * self.bandit.K)
        self.coef = coef
        
    def run_one_step(self):
        self.total_count += 1
        ucb = self.estimates + self.coef * np.sqrt(
            np.log(self.total_count) / (2 * (self.counts + 1))) # 计算上置信界 
        k = np.argmax(ucb) # 选出上置信界最大的拉杆
        r = self.bandit.step(k)
        self.estimates[k] += 1. / (self.counts[k] + 1) * (r - self.estimates[k])
        return k 

# np.random.seed(1)
# UCBSolver = UCB(bandit_10_arm, 0.1)
# UCBSolver.run(5000)
# plot_results([UCBSolver], ["UCBSolver"])

class BanditExperiment:
    def __init__(self, k=10, seed=1):
        self.k = k
        self.seed = seed
        self.bandit = None
        self.solvers = []
        self.solver_names = []
    
    def reset_bandit(self):
        np.random.seed(self.seed)
        self.bandit = BernoulliBandit(self.k)  
        print(f"随机生成了一个{self.k}臂BernoulliBandit")
        print(f"最优拉杆:{self.bandit.best_idx}, 概率:{self.bandit.best_prob:.4f}")

    def add_solver(self, solver_class, name=None, **kwargs):
        '''
        solver_class: EpsilonGreedy / DecayingEpsilonGreedy / UCB
        kwargs: 算法参数
        '''
        solver = solver_class(self.bandit, **kwargs)
        self.solvers.append(solver)
        self.solver_names.append(name if name is not None else
                                 solver_class.__name__)

    def run(self, num_steps=5000):
        for solver in self.solvers:
            solver.run(num_steps)

    def report(self):
        for name, solver in zip(self.solver_names, self.solvers):
            print(f"{name} 的累积懊悔: {solver.regret:.4f}")
    
    def plot(self):
        plot_results(self.solvers, self.solver_names)
        
# np.random.seed(1)
# coef = 1  # 控制不确定性比重的系数
# UCB_solver = UCB(bandit_10_arm, coef)
# UCB_solver.run(5000)
# print('上置信界算法的累积懊悔为：', UCB_solver.regret)
# plot_results([UCB_solver], ["UCB"])
        
# UCB_test = BanditExperiment()
# UCB_test.reset_bandit()
# UCB_test.add_solver(UCB, "UCBEpsilon", coef=1)
# UCB_test.run()
# UCB_test.report()
# UCB_test.plot()

class ThompsonSampling(Solver):
    '''每个拉杆都维护一个Beta分布'''
    def __init__(self, bandit):
        super(ThompsonSampling, self).__init__(bandit)
        self._a = np.ones(self.bandit.K) # 列表，表示每根拉杆奖励为1的次数
        self._b = np.ones(self.bandit.K) # 奖励为0的次数

    def run_one_step(self):
        samples = np.random.beta(self._a, self._b) # 按照Beta分布采样一组奖励样本
        k = np.argmax(samples) # 选出采样奖励最大的拉杆
        r = self.bandit.step(k)

        # 更新Beta分布的参数
        self._a[k] += r 
        self._b[k] += (1 - r)
        return k

test = BanditExperiment()
test.reset_bandit()
test.add_solver(ThompsonSampling, name="ThompsonSampling")
test.run()
test.report()
test.plot()
            


















        
