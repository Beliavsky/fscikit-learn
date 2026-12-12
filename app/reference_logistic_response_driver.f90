program reference_logistic_response_driver
 use sklearn_common,only:dp
 use sklearn_linear_model,only:logistic_regression
 use sklearn_logistic_lbfgs,only:logistic_loss_gradient,logistic_raw_prediction
 implicit none
 type(logistic_regression),target::model
 real(dp),allocatable::x(:,:),query(:,:),weight(:),point(:,:),gradient(:,:),raw(:,:),values(:,:)
 real(dp)::loss
 integer,allocatable::target(:)
 integer::n,p,nq,count,i,j,unit
 character(1024)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)n,p,nq,count,model%c,model%tol,model%max_iter
 allocate(x(n,p),query(nq,p),target(n),weight(n),point(1,p+1),gradient(1,p+1),raw(n,1))
 do i=1,n
  read(unit,*)x(i,:)
 end do
 do i=1,nq
  read(unit,*)query(i,:)
 end do
 read(unit,*)target;weight=1
 do i=1,count
  read(unit,*)point
  call logistic_raw_prediction(point,raw,dense=x)
  call logistic_loss_gradient(point,target,weight,1/(model%c*n),loss,gradient,dense=x)
  write(*,'(*(es26.17e3,1x))')loss,gradient,raw
 end do
 close(unit)
 call model%fit(x,target)
 write(*,'(a)')'#solver '//trim(model%solver_used_)
 write(*,'(i0)')model%n_iter_
 write(*,'(*(es26.17e3,1x))')model%coef_,model%intercept_
 values=model%decision_function(query);write(*,'(*(es26.17e3,1x))')values
 values=model%predict_proba(query);write(*,'(*(es26.17e3,1x))')values
 values=model%predict_log_proba(query*1000);write(*,'(*(es26.17e3,1x))')values
end program
