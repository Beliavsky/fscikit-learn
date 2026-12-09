program test_kmeans_seeding_rounding
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:mini_batch_kmeans
 use sklearn_standard_scaling,only:standard_scaler
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_kmeans_seeding,only:kmeans_plusplus_state
 use,intrinsic::ieee_exceptions
 implicit none
 type(legacy_random_state)::data_rng,rng
 type(standard_scaler)::scale
 type(mini_batch_kmeans)::model
 real(dp)::x(48,3),q(5,3)
 real(dp),allocatable::z(:,:),query(:,:),centers(:,:)
 integer::i,j,discard,subset(7)
 integer,allocatable::indices(:)
 logical::before(size(ieee_all)),after(size(ieee_all)),flag
 call data_rng%seed(1450)
 do i=1,48
  do j=1,3
   x(i,j)=.05_dp+1.95_dp*data_rng%uniform()
  enddo
 enddo
 do i=1,5
  do j=1,3
   q(i,j)=.05_dp+1.95_dp*data_rng%uniform()
  enddo
 enddo
 x(:,3)=x(:,3)+.8_dp*x(:,1);q(:,3)=q(:,3)+.8_dp*q(:,1)
 scale%with_mean=.false.;z=scale%fit_transform(x);query=scale%transform(q)
 call rng%seed(0)
 do i=1,7
  discard=rng%integer_index(48)
 enddo
 do i=1,7
  subset(i)=rng%integer_index(48)
 enddo
 call require(all(subset==[20,22,37,24,7,25,25]),'Source initialization subset')
 do i=1,size(ieee_all)
  call ieee_get_halting_mode(ieee_all(i),before(i))
 enddo
 call ieee_set_flag(ieee_underflow,.true.)
 call kmeans_plusplus_state(z(subset,:),2,rng,centers,seed_indices=indices)
 call ieee_get_flag(ieee_underflow,flag)
 do i=1,size(ieee_all)
  call ieee_get_halting_mode(ieee_all(i),after(i))
 enddo
 call require(all(before.eqv.after).and.flag,'Seeding preserves halting modes and pending underflow')
 call ieee_set_flag(ieee_underflow,.false.)
 call require(all(indices==[2,5]),'KMeans++ resolves dense floating candidate costs as Source')
 model=mini_batch_kmeans(n_clusters=2,n_init=2,max_iter=4,batch_size=8,init_size=7, &
  random_state=0,max_no_improvement=-1,reassignment_ratio=0._dp)
 call model%fit(z)
 call require(all(model%predict(query)==[1,0,0,1,0]),'MiniBatch refit labels after competing initialization trials')
 call require(all(model%counts_==[92._dp,100._dp]),'MiniBatch refit training counts')
 call require(abs(model%score(query)+10.108515069806671_dp)<1.e-12_dp,'MiniBatch refit Source query score')
 print '(a)','KMeans seeding rounding native passed'
end program
