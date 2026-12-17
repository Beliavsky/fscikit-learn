program reference_bayesian_nullspace
 use sklearn_common,only:dp
 use sklearn_linear_model,only:bayesian_ridge
 implicit none
 type(bayesian_ridge)::model
 real(dp),allocatable::x(:,:),y(:),w(:),q(:,:)
 integer::n,p,m,mode,center,history,cap,i,u,v
 character(512)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,m,mode,center,history,cap,model%tol,model%alpha_init,model%lambda_init
 model%fit_intercept=center==1;model%compute_score=history==1;model%max_iter=cap
 allocate(x(n,p),y(n),w(n),q(m,p))
 do i=1,n
  read(u,*)x(i,:),y(i),w(i)
 enddo
 do i=1,m
  read(u,*)q(i,:)
 enddo
 close(u)
 select case(mode)
 case(0);call model%fit(x,y)
 case(1);call model%fit(x,y,w)
 case(2);call model%fit(x,reshape(y,[n,1]))
 case(3);call model%fit(x,reshape(y,[n,1]),w)
 end select
 write(v,*)model%n_features_in_,model%n_iter_
 write(v,*)model%coef_
 write(v,*)model%intercept_,model%alpha_,model%lambda_
 write(v,*)model%sigma_
 write(v,*)model%predict(x)
 write(v,*)model%predict_std(x)
 write(v,*)model%predict(q)
 write(v,*)model%predict_std(q)
 write(v,*)model%scores_
 write(v,*)model%x_offset_
 close(v)
end program
