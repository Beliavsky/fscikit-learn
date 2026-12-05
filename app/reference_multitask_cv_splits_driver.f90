program reference_multitask_cv_splits_driver
 use sklearn_common,only:dp
 use sklearn_multitask,only:multi_task_elastic_net_cv,multi_task_lasso_cv
 implicit none
 class(multi_task_elastic_net_cv),allocatable::model
 real(dp),allocatable::x(:,:),y(:,:),alphas(:),ratios(:),prediction(:,:)
 integer::u,v,kind,n,p,t,nf,f,k,grid,intercept,selection,seed,maxiter,ns
 integer,allocatable::before(:),after(:)
 real(dp)::tol,eps
 character(1024)::file
 character(20)::label
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)kind,n,p,t,nf,grid,intercept,selection,seed,maxiter,tol,eps
 read(u,*)k;allocate(alphas(k));read(u,*)alphas
 read(u,*)k;allocate(ratios(k));read(u,*)ratios
 allocate(x(n,p),y(n,t));read(u,*)x;read(u,*)y
 if(kind==0)then;allocate(multi_task_elastic_net_cv::model)
 else;allocate(multi_task_lasso_cv::model);end if
 allocate(model%splits(nf))
 do f=1,nf
  read(u,*)k;allocate(model%splits(f)%train(k));read(u,*)model%splits(f)%train
  read(u,*)k;allocate(model%splits(f)%test(k));read(u,*)model%splits(f)%test
 end do
 model%cv=99;model%n_alphas=5;model%eps=eps;model%tol=tol;model%max_iter=maxiter
 model%random_state=seed;model%fit_intercept=intercept/=0;model%selection='cyclic'
 if(selection/=0)model%selection='random'
 model%l1_ratios=ratios;if(grid==0)model%alphas=alphas
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 call model%fit(x,y);prediction=model%predict(x)
 call emit('coefficients',reshape(model%coef_,[size(model%coef_)]));call emit('intercept',model%intercept_)
 call emit('dual_gap',[model%dual_gap_]);call emit('iterations',[real(model%n_iter_,dp)])
 call emit('choice',[model%alpha_,model%l1_ratio_,model%best_mse_])
 call emit('alphas',reshape(model%alphas_,[size(model%alphas_)]));call emit('mse',reshape(model%mse_path_,[size(model%mse_path_)]))
 call emit('fold_iterations',real(reshape(model%fold_n_iter_,[size(model%fold_n_iter_)]),dp))
 call emit('fold_gaps',reshape(model%fold_dual_gaps_,[size(model%fold_dual_gaps_)]))
 call emit('fold_labels',real(model%fold_labels_,dp));call emit('fold_sizes',real(model%fold_test_sizes_,dp))
 call emit('prediction',reshape(prediction,[size(prediction)]))
 call emit('metadata',real([model%n_features_in_,size(model%coef_,1),model%n_splits_],dp))
 call emit('input',reshape(x,[size(x)]));call emit('target',reshape(y,[size(y)]))
 do f=1,size(model%splits)
  write(label,'(i0)')f
  call emit('train'//trim(label),real(model%splits(f)%train,dp));call emit('test'//trim(label),real(model%splits(f)%test,dp))
 end do
 call random_seed(get=after);call emit('preserved',real([merge(1,0,all(before==after))],dp))
contains
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
end program
