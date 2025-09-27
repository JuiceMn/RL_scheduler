# scheduler.py

import numpy as np
from collections import deque
import math
import itertools


from cores_and_tasks_batt import Core, Task, Battery
INF = float('inf')
from typing import List, Tuple, Optional, Callable, Deque
from itertools import chain

class Scheduler:
    def __init__(self,
                 cores: list[Core],            # list of Core objects
                 battery: Battery,          # Battery object
                 arrival_process: Callable[[int], List[Task]],  # callable gen for new tasks
                 M,                # window size
                 H,                # look‐ahead horizon
                 O_max,            # overflow‐vector length
                 L_max,            # time‐since‐arrival thermometer length
                 T_window,          # normalization window for t_since_start
                 feature_length    # fixed length of each task feature vector
                ):
        # --- Resource state
        self.num_steps = 0
        self.cores = cores
        self.I = len(cores) ## Holds your list of Core objects (each knows its multiplier FUs).
        # self.running_job = [None] * self.I
        # instead of a single slot per core, keep a queue
        self.pipeline: List[Deque[Task]]   = [deque() for _ in range(self.I)]
        self.finished_tasks: List[Task] = [] # finish tracking
        self.deadline_miss_in_active : List[Task] = []
        self.remainingTime: List[int]      = [0]*self.I ## “How many ticks left until core i is free?” Starts at 0 (idle).
        self.nextFreeTime:  List[int]      = [0]*self.I ## Holds the absolute clock‐time when each core will next be free—used to check look-ahead feasibility beyond just “is it idle right now.”
##################################################################################################################################################################################
##################################################################################################################################################################################
        # --- Battery + SSE
        self.hold_reward = 0.1  # constant reward for hold action
        self.charge_penalty = 5.0  # penalty when assigning during charging_flag
        self.battery = battery   # has .capacity, .charge_rate, .current
        self.charging_flag = False
        self.reach_100 = False  # “have we hit full capacity at least once?”
        self.backlog_extend = True  # “may we append new arrivals to backlog?”
        
##################################################################################################################################################################################
##################################################################################################################################################################################
        # --- Queues
        self.M = M ## Size of your sliding‐window of “visible” waiting jobs.
        self.activeQueue: Deque[Task] = deque(maxlen=M) ## Up to M jobs you feed into the state-vector each tick.
        self.backlog:     Deque[Task] = deque(maxlen=2*M) ## Extra arrived jobs waiting to fill the window when it shrinks.
##################################################################################################################################################################################
##################################################################################################################################################################################
        # --- Arrival process
        self.arrival = arrival_process ## A function you provide that returns a list of new Task objects arriving at time = tick.
##################################################################################################################################################################################
##################################################################################################################################################################################        # --- Look‐ahead + overflow + thermometer
        self.H     = H ## How far ahead (in ticks) you check core availability when validating an assign.
        self.O_max = O_max ## Max length of the “overflow” binary vector.
        self.L_max = L_max ## Max length of the “time‐since‐last‐arrival” thermometer.
        self.t_since_arrival = 0 ## Counts ticks since the most recent new‐job arrival (for that thermometer).
##################################################################################################################################################################################
##################################################################################################################################################################################
        # --- Time tracking
        self.t = 0 ## Global clock (in ticks).
        self.t_since_start = 0 ## “Burst counter” = ticks since last idle period.
        self.T_window = T_window ## ????Used to normalize t_since_start into [0,1]
        self.hold = 0
        self.hold_time = 0
##################################################################################################################################################################################
##################################################################################################################################################################################
        # --- task feathre lenght
        self.feature_length = feature_length
        self.completed_count = 0  # number of tasks finished so far
        self.completed_runtime_sum = 0.0  # sum of actual runtimes of finished tasks
        self.avg_runtime = 0.0  # avg runtime = completed_runtime_sum / completed_count
        self.total_waiting = 0.0
        self.num_assigned = 0
        self.avg_waiting = 0.0
        self.avg_slack = 0.0
        self.total_slack = 0.0
        # for the reward
        self.runtime_reward = 0.0
        self.waiting_reward = 0.0
        self.slack_reward = 0.0
        ########counters#####
        self.active_queue_miss_counter = 0
        self.finish_task_miss_counter = 0
        self.finish_on_time = 0
        self.nowcounter = 0
##################################################################################################################################################################################
##################################################################################################################################################################################
    # --- rst

    def reset(self) -> List[float]:
        """Reset everything to start a new episode.
        Resets all clocks, queues, cores, and battery to initial conditions.

        Pulls in any tasks arriving at time 0 into the backlog, then fills the active window via _refill_queue().

        Returns the initial state vector for RL to observe.
        """
        self.t = 0
        self.num_steps = 0
        self.t_since_start = 0
        self.t_since_arrival = 0
        self.num_assigned = 0
        self.runtime_reward = 0
        self.waiting_reward = 0
        self.slack_reward = 0
        self.avg_waiting = 0
        self.avg_slack = 0
        self.avg_runtime= 0
        self.total_waiting = 0
        self.total_slack = 0
        self.finish_task_miss_counter = 0
        self.finish_on_time = 0
        self.active_queue_miss_counter = 0
        for i in range(self.I):
            self.pipeline[i].clear()
            self.remainingTime[i] = 0
            self.nextFreeTime[i]  = 0
        self.battery.current = self.battery.capacity
        self.activeQueue.clear()
        self.backlog.clear()
        self.finished_tasks.clear()
        for job in self.arrival(self.t):
            self.backlog.append(job)
        self._refill_queue()
        return self.build_state()
    ##################################################################################################################################################################################
    ##################################################################################################################################################################################
    def build_state(self) -> List[float]:
        """Return the full state vector as a flat list or array.
        Part A: For each core i, append its 4-bit capability vector + 1 scalar remainingTime
        """
        state = []

        # A) Cores: caps + remainingTime
        for i, core in enumerate(self.cores):
            state.extend(core.capabilities_bits())   # 4 bits
            state.append(self.remainingTime[i])      # 1 scalar
##################################################################################################################################################################################
##################################################################################################################################################################################
        # B) Battery + SSE
        """
        Part B:

        Normalized State‐Of‐Charge
        Normalized charging rate
        Normalized SSE (computed in _compute_SSE
        """
        # charging_flag = self.charging_flag
        soc_norm = self.battery.current / self.battery.capacity
        r_norm = self.battery.get_charge_rate(self.t) / self.battery.capacity
        sse, _ = self._compute_SSE()
        sse_norm = sse / self.battery.capacity
        # state += [charging_flag,
        state += [soc_norm, r_norm, sse_norm]
        # print (soc_norm, sse)
##################################################################################################################################################################################
##################################################################################################################################################################################
        # # C) Optional: t_since_start normalized
        # """
        #    Part C: One scalar = “normalized burst counter
        # """
        # t_norm = min(self.t_since_start, self.T_window) / self.T_window
        # state.append(t_norm)
        # fellan zaman hazf mishe 
##################################################################################################################################################################################
##################################################################################################################################################################################
        # D) Queue window: up to M tasks

          ##Part D: For each of the M slots
          ## f a job is present, call job.feature_vector(t) (should return 24 dims).
          ## esle pad with zeros.
        for idx in range(self.M):

            if idx < len(self.activeQueue):
                # print('---_', idx)
                job = self.activeQueue[idx]
                vec = job.feature_vector(self.t)
                waiting1 = vec[0]
                # ignore old slack vec[1]
                bits = vec[2:6]  # four bits
                rt_est_vals = vec[6:6 + self.I]  # I floats
                WCEC_vals = vec[6 + self.I:6 + 2 * self.I]  # I floats

                new_slack = self.compute_job_slack(job)
                state.extend([
                    waiting1,
                    new_slack,
                    *bits,
                    *rt_est_vals,
                    *WCEC_vals,
                ])
                # print([
                #     waiting1,
                #     new_slack,
                #     *bits,
                #     *rt_est_vals,
                #     *WCEC_vals,
                # ])
            else:
                state.extend([0.0] * self.feature_length)
##################################################################################################################################################################################
##################################################################################################################################################################################
        # Running_tasks :
        for idx in range(self.I):
            if self.pipeline[idx]:
                job, exec_t, finish_t, _ = self.pipeline[idx][0]
                remaining_time = finish_t - self.t
                vec = job.feature_vector(self.t)
                waiting = vec[0]
                # ignore old slack vec[1]
                ## now I sue mni-raw compute_job_slack(job) maybe I should use remaininig_time insteasd !
                bits = vec[2:6]
                state.extend([waiting, self.compute_job_slack(job), *bits, remaining_time, job.WCEC[idx]])
                # state.extend([0.0] *(self.feature_length-5))
                # print([waiting, self.compute_job_slack(job), *bits, remaining_time, job.WCEC[idx] ], '---------> RUNNING')
            else :
                state.extend([0.0] * 8)
##################################################################################################################################################################################
##################################################################################################################################################################################

        # E) Overflow vector
        """
        Omax-lenght length thermometer of 1’s = how many tasks are beyond your window.
        """
        overflow = max(0, len(self.activeQueue)+len(self.backlog)-self.M)
        ones = min(overflow, self.O_max)
        state += [1]*ones + [0]*(self.O_max-ones)
##################################################################################################################################################################################
##################################################################################################################################################################################
        # F) Time‐since‐arrival thermometer
        """
        lmax-length thermometer counting ticks since last arrival.
        """
        ones = min(self.t_since_arrival, self.L_max)
        state += [1]*ones + [0]*(self.L_max-ones)
##################################################################################################################################################################################
##################################################################################################################################################################################
        return state

##################################################################################################################################################################################
##################################################################################################################################################################################

    #################compute_SSE############
    def _compute_SSE(self) -> Tuple[float, float]:
        # If there are literally no pending jobs anywhere, just return current SoC
        if not self.activeQueue and not self.backlog:
            return self.battery.current, 100000 # just for test


        # 1) Pool both active‐window tasks and backlog tasks
        t1= self.t
        all_tasks = list(chain(self.activeQueue, self.backlog))

        # 2) Compute the furthest deadline among them
        max_deadline = max(job.deadline for job in all_tasks)

        # 3) Keep only those whose deadline falls within your look‐ahead horizon
        jobs = [j for j in all_tasks]
                #if j.arrival_time >= t1 and j.deadline <= max_deadline ]

        if not jobs:
            return self.battery.current, 100000
                                    # just for test

############################calssic method##########################################
        # # 4) Stack requirement‐bits and WCEC
        # Req = np.array([
        #     [j.req_exact_int, j.req_approx_int, j.req_exact_fp, j.req_approx_fp]
        #     for j in jobs
        # ], dtype=bool)  # shape (N,4)
        # W = np.array([j.WCEC for j in jobs], dtype=float)  # shape (N,I)
        # # 5) Core capability matrix
        # Caps = np.array([
        #     core.capabilities_bits()
        #     for core in self.cores
        # ], dtype=bool)  # shape (I,4)
        # feas = ~(Req[:, None, :] & ~Caps[None, :, :]).any(axis=2)  # shape (N,I)
        # # 7) For each job pick its cheapest feasible WCEC
        # # min_w = np.min(np.where(feas, W, np.inf), axis=1)  # shape (N,)
        # feasible_W = np.where(feas, W, np.nan)  # shape (N,I)
        # avg_w = np.nanmean(feasible_W, axis=1)  # shape (N,)
        # g = float(np.nansum(avg_w))
        # g = float(min_w.sum())
##########################new_one############################################
            # 6) Build your new feasibility mask
        feas = np.array([
            [self.check_capability(job, core)
             for core in self.cores]
            for job in jobs
        ], dtype=bool)  # shape (N,I)
        # 7) Compute per‐job average WCEC over *those* feasible cores
        W = np.array([np.round(j.WCEC, 3) for j in jobs], dtype=float)  # (N,I)
        finite_w = W.copy()
        finite_w[~feas] = 0
        num_feas = feas.sum(axis=1)  # (N,)
        avg_wcec = finite_w.sum(axis=1) / num_feas
        # 8) Sum up reserved energy
        g = float(avg_wcec.sum())
        
###############################################################


        # 9) Predict total incoming energy until the furthest deadline
        t1_ms = self.t
        t2_ms = max(job.deadline for job in all_tasks)
        delta_ms = t2_ms - t1_ms
        # print(delta_ms)
        # how many 15-min slots fit in that interval?
        # (round up so partial slots still count)
        interval = self.battery.rate_process.interval_ms
        horizon_slots = int((delta_ms + interval - 1) // interval)
        # print(horizon_slots)
        # call your solar‐forecast once
        abs_t1 = self.battery._start_offset_ms + t1
        incoming_rates = self.battery.rate_process.forecast(abs_t1, horizon_slots)
        # print(incoming_rates)
        incoming = sum(incoming_rates) * delta_ms
        # print(incoming)
        # print(incoming)
        # print('*' * 40)

        # 10) SSE = current + incoming − reserved
        SSE = self.battery.current + incoming - g
        # print(f'SSE:{SSE}, ---, battery.current:{self.battery.current}, ---, incoming:{incoming}, ---, g:{g}')
        # print(self.battery.current)
        # print(SSE)
        T_energy_slack = SSE / incoming if incoming > 0 else 100000 # just for test
        # print('exit3')
        # print(T_energy_slack)
        return SSE, T_energy_slack

    ##################################################################################################################################################################################
##################################################################################################################################################################################
    def check_assign(self, i: int, m: int) -> Optional[bool]:
        """
        Returns None if assign(i,m) is valid, else a string reason code:
         - 'overflow'        window overflow
         - 'capability'      multiplier req vs. core cap
         - 'timing'          lookahead deadline
         - 'runtime'         INF (impossible runtime)
         - 'energy'          instant battery
         - 'budget'          SSE/future-budget
        """
        if m >= len(self.activeQueue):
            # print('out of range !')
            return False

        job  = self.activeQueue[m]
        core = self.cores[i]

        if not self.check_capability (job, core):
            # print('bitwise')
            return False
        # 1) multiplier‐requirement vs. capability
        # req = np.array([job.req_exact_int, job.req_approx_int,
        #                 job.req_exact_fp,  job.req_approx_fp], dtype=bool)
        # cap = np.array(core.capabilities_bits(), dtype=bool)
        # # print(req, job.task_name)
        # # print(cap, i)
        # # print (np.any(req & ~cap))
        # # print('='*30)
        # if np.any(req & ~cap):
        #     print('bitwise')
        #     return False

        # 2) timing look-ahead + impossible runtime
        start  = max(self.t, self.nextFreeTime[i])
        finish = start + job.rt_est[i]
        if job.rt_est[i] == INF:
            return False

        if finish > self.t + self.H :
            # print ('damn H')
            return False

        # 3) instant battery
        if self.battery.current < job.WCEC[i]:
            # print ('damn charge')
            return False

        # # 4) SSE / future-budget
        # if self._compute_SSE() - job.WCEC[i] < 0:
        #     return 'budget'
        # print('we reach this shit !?')
        # print(m, 'belong to before valid assign ')
        return True  # all good

    ##################################################################################################################################################################################
##################################################################################################################################################################################
    def assign(self, i: int, m: int) -> None:
        # print(m)
        # print ('*' * 10 )
        # print ((self.activeQueue[5]))
        # print (len(self.activeQueue), len(self.backlog))
        job = self.activeQueue[m]
        energy_consumption = job.WCEC[i]
        execution_time = job.rt_est[i]  # execution time on core i
        finish_time = max(self.t, self.nextFreeTime[i]) + execution_time  # actual finish time
        self.pipeline[i].append((job, execution_time, finish_time, energy_consumption))  # Appending the tuple
        ####################################
        start_time = max(self.t, self.nextFreeTime[i])
        end_time = start_time + job.rt_est[i]
        self.nextFreeTime[i] = end_time
        self.remainingTime[i] = end_time - self.t
        #####################################
        job.start_time = start_time
        job.finish_time = end_time
        ####################################
        # self.battery.current = max(0.0, self.battery.current - job.WCEC[i])
        del self.activeQueue[m]
        self._refill_queue()
##################################################################################################################################################################################
##################################################################################################################################################################################
    def step(self, action1: Tuple[str, int, int], action2: int) :
        cmd, i, m = action1
        delay = action2
        self.num_steps += 1

        # Case 1: a valid assignment
        if cmd == 'assign' and self.check_assign(i, m) :
            # perform assignment exactly as before
            # print(m,i, len(self.activeQueue), len(self.backlog), cmd, self.t)
            self.assign(i, m)
            # self._advance_time() tested
            # base_reward = self._compute_reward()
            # penalty = self.charge_penalty if self.charging_flag else 0.0
            # reward = base_reward - penalty

        # Case 2: agent chose hold
        elif cmd == 'hold':
            # print(cmd, delay)
            # mark that we held this timestep
            self.hold = 0 # stuck at zero (gnd)
            # advance time once
            self.hold_time = delay
            self._advance_time()
            # use your hold reward
            # reward = self.hold_reward

        # Case 3: invalid assign – treat like hold but without setting hold flag twice
        else:
            # print('ff')
            self._advance_time()
            # reward = self.hold_reward

        state  = self.build_state()
        done   = self._is_done()
        reward = self._compute_reward()
        info = {
            'episode': {
                'r': reward,
                'length': self.num_steps,
                'time': self.t
            },
            'bad_transition': False
        }
        # print (cmd)
        # if i is not None and m is not None :
        #     print(i*m)
        garbage = 0
        return state, reward, done, garbage,  info

    ##################################################################################################################################################################################
##################################################################################################################################################################################
    # def _advance_time(self):
    #     self.t += 1
    #     for i in range(self.I):
    #         if self.remainingTime[i] > 0:
    #             self.remainingTime[i] -= 1
    #             # if the very next job in pipeline just hit its finish_time
    #             if (self.pipeline[i]
    #                     and getattr(self.pipeline[i][0], 'finish_time', None) == self.t):
    #                 job = self.pipeline[i].popleft()
    #                 self._finish_core(job)
    #     delta = self.battery.get_charge_rate(self.t)
    #     self.battery.current = min(self.battery.capacity,
    #                                self.battery.current + delta)
    #     new_jobs = self.arrival(self.t)
    #     if new_jobs:
    #         self.backlog.extend(new_jobs)
    #         # sort backlog by increasing deadline
    #         self.backlog = deque(sorted(self.backlog, key=lambda job: job.deadline))
    #         self.t_since_arrival = 0
    #     else:
    #         self.t_since_arrival += 1
    #     if any(rt > 0 for rt in self.remainingTime) or self.activeQueue:
    #         self.t_since_start += 1
    #     else:
    #         self.t_since_start = 0
    #     self._refill_queue()
    #     return self.build_state()
##################################################################################################################################################################################

    def get_remaining_times(self):
        """
        This function calculates the remaining time for tasks in all cores' pipelines.
        It returns a list of remaining times.
        """
        remain = []  # List to store the remaining time for tasks in all cores

        for i in range(self.I):
            if self.pipeline[i]:
                # Get the finish time of the first task in the pipeline
                _, _, finish_t, _ = self.pipeline[i][0]
                remaining_time = finish_t - self.t
                # Add the remaining time to the remain list
                remain.append(remaining_time)

        return remain

    ##################################################################################################################################################################################
    def _advance_time(self):
        """
        Advance time either by a hold interval (if self.hold == 1) or by the next
        task‐completion interval.  In both cases, pop finished jobs, charge the battery,
        process new arrivals, update counters, and refill the active window.
        """
        # 1) Determine the elapsed interval dt
        if self.hold == 1:
            # Use the hold_time (must be set elsewhere) as dt
            dt = self.hold_time
            # reset the hold flag
            self.hold = 0

        else:
            # Normal mode: jump to next completion
            remain = self.get_remaining_times()
            dt_temp = min(remain) if remain else INF
            if hasattr(self.arrival, "delta_to_next_arrival"):
                next_arrival_dt = self.arrival.delta_to_next_arrival(self.t)
            else:
                next_arrival_dt = INF  # fallback if using a plain callable
            dt = min(dt_temp, next_arrival_dt)
            if not math.isfinite(dt) or dt <= 0:
                dt = 1.0  # idle tick fallback to avoid stalling
        # *) updating Horizon
        self.H += dt ## the logic should be tested
        # 2) Charge the battery over dt
        self.battery.charge(dt, self.t)
        # print (self.battery.current)
        # print(self.battery.charge(dt, self.t), self.battery.current)

        # 3) Advance the clock
        old_t = self.t
        self.t += dt
        # 4) Pop any finished jobs from each core’s pipeline
        # for loop and removing from the list buge warning !
        for i in range(self.I):
            if self.remainingTime[i] > 0:
                # print(self.remainingTime, self.t)
                self.remainingTime[i] = max (0, (self.remainingTime[i] - dt))
            if self.pipeline[i]:
                job, exec_t, finish_t, energy_consumption = self.pipeline[i][0] # energy_consumption was granted as well
                remaining = finish_t - self.t
                if remaining <= 0:
                    self.battery.current = max(0.0, self.battery.current - energy_consumption)
                    self.pipeline[i].popleft()
                    self._finish_core(job, energy_consumption)
        # deadline miss !
        for idx in range(self.M):
            if idx < len(self.activeQueue):
                jobb = self.activeQueue[idx]
                # print(self.compute_job_slack(jobb))
                if self.compute_job_slack(jobb) < 0 :
                    # print(jobb.deadline, jobb.arrival_time, jobb.task_name)
                    self.active_queue_miss_counter+=1
                    self.deadline_miss_in_active.append(jobb)
                    del self.activeQueue[idx]

        # print(self.remainingTime)
        # 5) New arrivals if allowed
        new_jobs = self.arrival(self.t)
        if self.backlog_extend and new_jobs:
            self.backlog.extend(new_jobs)
            self.backlog = deque(sorted(self.backlog, key=lambda job: job.deadline)) # need to be tested !
            self.t_since_arrival = 0
        else:
            self.t_since_arrival += 1

        # 6) Update burst counter
        if any(rt > 0 for rt in self.remainingTime) or self.activeQueue:
            self.t_since_start += 1
        else:
            self.t_since_start = 0

        # 7) Refill active window
        self._refill_queue()

    #######################################################
    def _check_battery_and_sse(self):
        """
        1) Compute SSE; if it’s negative, stop extending backlog this tick.
        2) If battery <= 20 and we’ve never hit 100% before, start charging mode.
        """
        sse, _ = self._compute_SSE()
        # 1) block or allow backlog growth
        if not self.charging_flag :
            self.backlog_extend = (sse <= 0)

        # 2) track charging_flag & reach_100
        if self.battery.current <= 10.0 and not self.reach_100:
            self.charging_flag = True
    #######################################################
    def _refill_queue(self):
        # print(len(self.backlog))
        while len(self.activeQueue) < self.M and self.backlog:
            job = self.backlog.popleft()
            # print(self.t - job.arrival_time)
            self.activeQueue.append(job)
            # self.nowcounter += 1
            # print(self.nowcounter, self.t, job.task_name)
##################################################################################################################################################################################
##################################################################################################################################################################################

    def _finish_core(self, job, ent):
        if job is None:
            return  # nothing was actually running
        self.finished_tasks.append(job)
        job.finished_on_time = job.finish_time <= job.deadline
        if job.finished_on_time:
            self.finish_on_time += 1
        ### computing_reward :
        Energy = ent
        vec = job.feature_vector(self.t)
        waiting = vec[0]
        ##
        self.num_assigned += 1
        self.waiting_reward = waiting + self.avg_waiting
        # Energy Instead of time
        self.runtime_reward = self.avg_runtime + max(10, Energy)   # threshold for reward
        ## now I sue mni-raw compute_job_slack(job)  !
        self.slack_reward = self.compute_job_slack(job) + self.avg_slack
        ## update_total/data
        self.total_waiting += waiting
        delta = Energy - self.avg_runtime
        self.total_slack += self.compute_job_slack(job)
        ## update_avg
        self.avg_runtime += delta / self.num_assigned
        self.avg_waiting = self.total_waiting / self.num_assigned  # update the avg
        self.avg_slack = self.total_slack / self.num_assigned

##################################################################################################################################################################################
#########################################################################################

    def _compute_reward(self) -> float:
        # blending weights
        alpha, beta, gamma = 0.5, 0.3, 0.2
        c         = float(self.num_assigned)
        # print(c)
        runtime_t = float(self.runtime_reward)
        waiting_t = float(self.waiting_reward)
        slack_t   = float(self.slack_reward)
        denom     = alpha * runtime_t + beta * waiting_t + gamma * slack_t
        # print(denom)
        if denom <= 0.0:
            return c
        else:
            sse_ , x = self._compute_SSE()
            # print(sse_)
            # print(x)
            # print(c)
            return ((c + 1.0) / denom) #+ sse_ # need to think about is for better Reward_function !

#################slack_per_job#############################################################################################################
    def compute_job_slack(self, job: Task) -> float:
        """Compute slack = time‐until‐dl minus earliest‐possible finish time."""
        t0 = self.t
        # build requirement mask

        feas = np.array(
            [self.check_capability(job, core)
             for core in self.cores], dtype=bool)
        # print(feas, job.task_name)
        # if no core can run it, slack = -inf (or large negative)
        # need to check why it can't run on any core 1

        if not feas.any():
            print('no core to run ! ')
            return - 1000000
        # compute finish times on each feasible core
        demands = []
        for i, ok in enumerate(feas):
            if not ok:
                continue
            wait_i   = self.remainingTime[i]
            demand_i = wait_i + job.rt_est[i]
            demands.append(demand_i)
            # print(demands, '---', i)
        h =np.min(np.array(demands))
        # print (h, '****')
        # if sum (self.remainingTime ) != 0 :
        #     print(self.remainingTime, '%%%%%%')


        # print(job.deadline, t0, h)
        return (job.deadline - t0) - h


##################################################################################################################################################################################
#########################################################################################

    def compute_max_idle(self) -> int:
        """
        Δ = min(
           ⌊SSE / instant_charge_rate⌋,
           min_j job_slack(j)
        )
        where j ranges over both activeQueue and backlog.
        """
        # --- 1) energy‐based idle horizon ---
        _, max_idle_energy = self._compute_SSE()



        # --- 2) job‐slack‐based horizon ---
        all_jobs = itertools.chain(self.activeQueue, self.backlog)
        slacks = [self.compute_job_slack(j) for j in all_jobs]
        if slacks:
            max_idle_slack = (min(slacks))
        else:
            # no jobs at all ⇒ no deadline constraint
            max_idle_slack = 1000000

        # --- 3) take the more conservative bound, but non‐negative ---
        # print(max_idle_energy)
        delta = max(0, min(math.floor(max_idle_energy), max_idle_slack))
        return delta
########################Done#####################
    def _is_done(self) -> bool:
        # e.g. fixed horizon
         #default was 3600000
        return self.t>= 5_000_000 and len(self.activeQueue)==0  and len(self.backlog)==0
    def check_capability (self, job, core)-> Optional[bool]:
        # build boolean arrays of length 4
        req = np.array([
            job.req_exact_int,
            job.req_approx_int,
            job.req_exact_fp,
            job.req_approx_fp,
        ], dtype=bool)
        cap = np.array(core.capabilities_bits(), dtype=bool)

        # 1) if there are no requirements at all, it’s always fine
        if not req.any():
            return True

        # 2) compute “ok” masks for each category
        int_ok = cap[0] | cap[1]  # core has either exact‐int or approx‐int
        fp_ok = cap[2] | cap[3]  # core has either exact‐fp  or approx‐fp

        # 3) build four failure conditions
        exact_int_fail = req[0] & ~cap[0]  # needed exact‐int but core lacks it
        exact_fp_fail = req[2] & ~cap[2]  # needed exact‐fp  but core lacks it
        approx_int_fail = req[1] & ~int_ok  # needed approx‐int  but core lacks any int
        approx_fp_fail = req[3] & ~fp_ok  # needed approx‐fp  but core lacks any fp

        # 4) if *any* of those is true, capability check fails
        if exact_int_fail or exact_fp_fail or approx_int_fail or approx_fp_fail:
            return False

        return True



    def render(self, mode='human'):
        # print(f"\n=== Time = {self.t} ===")

        # Active window
        # print("Active Queue:")
        # for idx, job in enumerate(self.activeQueue):
        #     print(f"  [{idx:2d}] {job.task_name}  arr={job.arrival_time}  dl={job.deadline}")

        # # Active_miss_deadline
        # for job in self.deadline_miss_in_active :
        #     print(f"   • {job.task_name}  → miss deadline")

        # # Backlog
        # print("Backlog:")
        # for job in self.backlog:
        #     print(f"   • {job.task_name}  arr={job.arrival_time}  dl={job.deadline}")

        # # Running pipelines
        # print("Running on cores:")
        # for i, pipe in enumerate(self.pipeline):
        #     if not pipe:
        #         print(f"  Core {i}: (idle)")
        #     else:
        #         print(f"  Core {i}:")
        #         for job, exec_t, finish_t, energy_consumption in pipe:
        #             rem = max(0, finish_t - self.t)
        #             print(f"     • {job.task_name}  finish@{finish_t}  rem={rem}")

        # Finished tasks
        # print("Finished Tasks:")
        idx =0
        # if not self.finished_tasks:
        #     # pass
        #     # print("(none yet)")
        #     x = 0
        # else:
        #     while idx > len(self.finished_tasks):
        #         job = self.finished_tasks[idx]
        #         # status = "OK" if job.finished_on_time else "MISSED"
        #         if job.finished_on_time:
        #             status = "OK"
        #             self.finish_on_time += 1
        #             del self.finished_tasks[idx]
        #         else :
        #             status = "MISSED"
        #             self.finish_task_miss_counter += 1
        #             del self.finished_tasks[idx]
        #         idx += 1

            # print(f"   • {job.task_name}  fin@{job.finish_time}  dl={job.deadline} → {status}")

            # print(f'number of finish on time : {self.finish_on_time}')
            # print(f'number of finish off time : {self.finish_task_miss_counter}')
            # print(f'number of miss in active queue: {self.active_queue_miss_counter}')


        # print("=" * 30)
